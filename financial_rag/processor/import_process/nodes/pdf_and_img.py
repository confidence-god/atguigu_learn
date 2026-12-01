"""PDF 异步转 Markdown（MinerU）与金融图表识别归档节点（T-09）。

包含两个全异步节点（均遵循 Claim-Check，仅读写磁盘工件路径，不向 State 写入全文）：
1. `PdfToMdNode` (`pdf_to_md_node`):
   - 优先通过 `httpx.AsyncClient` 调用 `MINERU_BASE_URL` HTTP API；
   - 若 HTTP API 不可达或显式指定 CLI 模式，自动回退 `asyncio.create_subprocess_exec("mineru", ...)` 异步子进程；
   - 仅返回 `{"md_file_path": ...}`。
2. `MdImgNode` (`md_img_node`):
   - 读取 `md_file_path`，扫描同级 `images/` 目录中被 MD 引用的图表；
   - 上传至 MinIO `images/{doc_id}/{image_name}`，并用 DashScope VLM（`CHART_VLM_SYSTEM_PROMPT`，`max_tokens=512`）生成中文指标摘要写回 MD；
   - 落盘至 `enriched_md_path`，仅返回 `{"enriched_md_path": ...}`。
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import zipfile

import httpx

from financial_rag.core.exceptions import (
    FileProcessingError,
    ImageProcessingError,
    PdfConversionError,
    StateFieldError,
)
from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.import_process.state import ImportGraphState
from financial_rag.prompt.import_prompt import CHART_VLM_SYSTEM_PROMPT, CHART_VLM_USER_PROMPT

_IMAGE_EXTENSIONS: Set[str] = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
_MD_IMAGE_RE = re.compile(r"!\[(.*?)\]\((.*?)\)")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")

# VLM 并发信号量，防止同时发起过多图片推理触发限流
_VLM_SEMAPHORE = asyncio.Semaphore(3)


class PdfToMdNode(BaseNode):
    """MinerU 异步 PDF 转 Markdown 节点。"""

    name: str = "pdf_to_md_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        mineru_base_url: Optional[str] = None,
        use_cli_only: Optional[bool] = None,
        http_timeout: float = 300.0,
    ) -> None:
        super().__init__(config=config)
        self._mineru_base_url = mineru_base_url
        self._use_cli_only = use_cli_only
        self._http_timeout = http_timeout

    def _resolve_mineru_url(self) -> str:
        if self._mineru_base_url is not None:
            return self._mineru_base_url.strip().rstrip("/")
        return os.getenv("MINERU_BASE_URL", "").strip().rstrip("/")

    def _should_use_cli_only(self) -> bool:
        if self._use_cli_only is not None:
            return self._use_cli_only
        return os.getenv("MINERU_USE_CLI", "0").strip().lower() in {"1", "true", "yes"}

    async def _try_mineru_http(self, pdf_path: Path, out_dir: Path) -> Optional[Path]:
        base_url = self._resolve_mineru_url()
        if not base_url or self._should_use_cli_only():
            return None

        endpoint = f"{base_url}/file_parse"
        try:
            pdf_bytes = await asyncio.to_thread(pdf_path.read_bytes)
            async with httpx.AsyncClient(trust_env=False, timeout=self._http_timeout) as client:
                files = {"files": (pdf_path.name, pdf_bytes, "application/pdf")}
                data = {"return_md": "true", "return_images": "true", "backend": "pipeline"}
                resp = await client.post(endpoint, files=files, data=data)

            if resp.status_code != 200:
                self.logger.warning(
                    "MinerU HTTP API 返回非 200 状态 (%s): %s，准备回退本地 CLI",
                    resp.status_code,
                    resp.text[:200],
                )
                return None

            content_type = resp.headers.get("content-type", "").lower()
            out_dir.mkdir(parents=True, exist_ok=True)

            # 兼容返回 zip 包或 JSON（含 md_content / images）两种常见 MinerU API 响应格式
            if "zip" in content_type or resp.content[:2] == b"PK":
                zip_path = out_dir / f"{pdf_path.stem}.zip"
                await asyncio.to_thread(zip_path.write_bytes, resp.content)
                await asyncio.to_thread(self._extract_zip, zip_path, out_dir)
                return await asyncio.to_thread(self._locate_md_file, pdf_path.stem, out_dir)

            payload = resp.json()
            md_text = self._extract_md_from_json(payload)
            if not md_text:
                self.logger.warning("MinerU HTTP API 响应未包含 Markdown 文本，回退本地 CLI")
                return None

            md_path = out_dir / f"{pdf_path.stem}.md"
            await asyncio.to_thread(md_path.write_text, md_text, encoding="utf-8")
            return md_path
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError) as e:
            self.logger.warning("MinerU HTTP API 不可达 (%s): %s，回退本地 CLI", endpoint, e)
            return None
        except Exception as e:
            self.logger.warning("解析 MinerU HTTP API 响应失败: %s，回退本地 CLI", e)
            return None

    @staticmethod
    def _extract_zip(zip_path: Path, out_dir: Path) -> None:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)

    @staticmethod
    def _extract_md_from_json(payload: Any) -> str:
        if not isinstance(payload, dict):
            return ""
        if isinstance(payload.get("md_content"), str):
            return payload["md_content"]
        results = payload.get("results")
        if isinstance(results, dict):
            for item in results.values():
                if isinstance(item, dict) and isinstance(item.get("md_content"), str):
                    return item["md_content"]
        return ""

    @staticmethod
    def _resolve_mineru_executable() -> str:
        """优先定位当前 Python 解释器同环境的 mineru 可执行文件，再回退系统 PATH。"""
        py_dir = Path(sys.executable).resolve().parent
        candidates = (
            py_dir / "Scripts" / "mineru.exe",
            py_dir / "mineru.exe",
            py_dir / "mineru",
        )
        for cand in candidates:
            if cand.exists() and cand.is_file():
                return str(cand)
        return shutil.which("mineru") or "mineru"

    async def _run_mineru_cli(self, pdf_path: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        mineru_bin = self._resolve_mineru_executable()
        cmd = [
            mineru_bin,
            "-p",
            str(pdf_path),
            "-o",
            str(out_dir),
            "--backend",
            "pipeline",
        ]
        self.log_step("mineru_cli", f"启动异步子进程: {' '.join(cmd)}")
        # 清理代理环境变量并显式绕过回环地址，防止 Windows 系统代理劫持 MinerU 内部临时 API 健康检查（502）
        child_env = {
            k: v
            for k, v in os.environ.items()
            if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
        }
        existing_no_proxy = child_env.get("NO_PROXY") or child_env.get("no_proxy") or ""
        no_proxy_items = [item.strip() for item in existing_no_proxy.split(",") if item.strip()]
        for loopback in ("127.0.0.1", "localhost", "::1"):
            if loopback not in no_proxy_items:
                no_proxy_items.append(loopback)
        no_proxy_value = ",".join(no_proxy_items)
        child_env["NO_PROXY"] = no_proxy_value
        child_env["no_proxy"] = no_proxy_value

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=child_env,
            )
            stdout_bytes, _ = await proc.communicate()
            returncode = int(proc.returncode or 0)
        except NotImplementedError:
            # Windows SelectorEventLoop（如 uvicorn --reload）不支持 asyncio 子进程传输，
            # 降级到独立工作线程执行 subprocess.run，既不阻塞事件循环又保持相同环境隔离
            self.log_step(
                "mineru_cli_fallback",
                "当前事件循环不支持 create_subprocess_exec（Windows SelectorEventLoop），降级至 asyncio.to_thread(subprocess.run)",
            )
            try:
                completed = await asyncio.to_thread(
                    subprocess.run,
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=child_env,
                    check=False,
                )
            except FileNotFoundError as e:
                raise PdfConversionError(
                    "未找到本地 mineru 可执行命令，且 MinerU HTTP API 不可用",
                    node_name=self.name,
                    cause=e,
                ) from e
            stdout_bytes = completed.stdout or b""
            returncode = int(completed.returncode)
        except FileNotFoundError as e:
            raise PdfConversionError(
                "未找到本地 mineru 可执行命令，且 MinerU HTTP API 不可用",
                node_name=self.name,
                cause=e,
            ) from e

        if returncode != 0:
            tail = (stdout_bytes or b"").decode("utf-8", errors="replace")[-500:]
            raise PdfConversionError(
                f"MinerU CLI 执行失败 (exit={returncode}): {tail}",
                node_name=self.name,
            )

        md_path = await asyncio.to_thread(self._locate_md_file, pdf_path.stem, out_dir)
        if md_path is None:
            raise PdfConversionError(
                f"MinerU 执行完成但未在 {out_dir} 下找到生成的 Markdown 文件",
                node_name=self.name,
            )
        return md_path

    @staticmethod
    def _locate_md_file(stem: str, out_dir: Path) -> Optional[Path]:
        preferred = [
            out_dir / stem / "auto" / f"{stem}.md",
            out_dir / stem / f"{stem}.md",
            out_dir / f"{stem}.md",
        ]
        for cand in preferred:
            if cand.exists() and cand.is_file():
                return cand
        md_files = sorted(out_dir.rglob("*.md"))
        return md_files[0] if md_files else None

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        raw_file_path = str(state.get("raw_file_path") or "").strip()
        if not raw_file_path:
            raise StateFieldError(self.name, "raw_file_path", expected_type=str)

        pdf_path = Path(raw_file_path)
        if not pdf_path.exists():
            raise FileProcessingError(f"PDF 文件不存在: {pdf_path}", node_name=self.name)

        work_dir = Path(str(state.get("work_dir") or pdf_path.parent))
        mineru_out_dir = work_dir / "mineru_out"

        md_path = await self._try_mineru_http(pdf_path, mineru_out_dir)
        if md_path is None:
            md_path = await self._run_mineru_cli(pdf_path, mineru_out_dir)

        self.logger.info("PDF 转 Markdown 完成: %s", md_path)
        return {"md_file_path": str(md_path)}


# =============================================================================
# MdImgNode：金融图表上传 MinIO + VLM 中文指标摘要注入
# =============================================================================


@dataclass
class _ImageRef:
    name: str
    local_path: Path
    section_heading: str
    surrounding_context: str


def _extract_image_context(lines: List[str], image_name: str, window_chars: int = 240) -> Optional[Tuple[str, str]]:
    pat = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
    for idx, line in enumerate(lines):
        if not pat.search(line):
            continue

        heading = ""
        for up in range(idx, -1, -1):
            if _HEADING_RE.match(lines[up]):
                heading = lines[up].strip()
                break

        pre_lines = [l.strip() for l in lines[max(0, idx - 6) : idx] if l.strip() and not _MD_IMAGE_RE.match(l.strip())]
        post_lines = [
            l.strip()
            for l in lines[idx + 1 : min(len(lines), idx + 7)]
            if l.strip() and not _MD_IMAGE_RE.match(l.strip())
        ]
        pre_text = " ".join(pre_lines)[-window_chars:]
        post_text = " ".join(post_lines)[:window_chars]
        ctx = "\n".join(p for p in (heading, pre_text, post_text) if p).strip()
        return heading, ctx
    return None


def _scan_referenced_images(md_content: str, images_dir: Path) -> List[_ImageRef]:
    if not images_dir.exists() or not images_dir.is_dir():
        return []

    lines = md_content.splitlines()
    refs: List[_ImageRef] = []
    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        found = _extract_image_context(lines, img_path.name)
        if found is None:
            continue
        heading, ctx = found
        refs.append(
            _ImageRef(
                name=img_path.name,
                local_path=img_path,
                section_heading=heading,
                surrounding_context=ctx,
            )
        )
    return refs


class MdImgNode(BaseNode):
    """金融图表归档 MinIO + VLM 高信息密度中文摘要写回节点。"""

    name: str = "md_img_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        vlm_client: Optional[Any] = None,
        minio_client: Optional[Any] = None,
        vlm_summarize_fn: Optional[Callable[[Path, str, str], str]] = None,
        vl_model: Optional[str] = None,
        minio_bucket: Optional[str] = None,
        minio_endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(config=config)
        self._vlm_client = vlm_client
        self._minio_client = minio_client
        self._vlm_summarize_fn = vlm_summarize_fn
        self._vl_model = vl_model
        self._minio_bucket = minio_bucket
        self._minio_endpoint = minio_endpoint

    def _get_vl_model(self) -> str:
        return self._vl_model or os.getenv("VL_MODEL", "qwen3.5-omni-plus").strip() or "qwen3.5-omni-plus"

    def _get_minio_bucket(self) -> str:
        return self._minio_bucket or os.getenv("MINIO_BUCKET_NAME", "finance-rag-files").strip() or "finance-rag-files"

    def _get_minio_base_url(self) -> str:
        endpoint = self._minio_endpoint or os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000").strip()
        if endpoint.startswith(("http://", "https://")):
            return endpoint.rstrip("/")
        secure = os.getenv("MINIO_SECURE", "false").strip().lower() in {"1", "true", "yes"}
        scheme = "https" if secure else "http"
        return f"{scheme}://{endpoint.rstrip('/')}"

    def _call_vlm_sync(self, img_path: Path, file_title: str, img_context: str) -> str:
        if self._vlm_summarize_fn is not None:
            return self._vlm_summarize_fn(img_path, file_title, img_context)

        try:
            client = self._vlm_client
            if client is None:
                from financial_rag.utils.client.ai_clients import AIClients

                client = AIClients.get_openai()

            mime_type, _ = mimetypes.guess_type(str(img_path))
            mime_type = mime_type or "image/jpeg"
            b64_data = base64.b64encode(img_path.read_bytes()).decode("utf-8")

            user_text = (
                f"{CHART_VLM_USER_PROMPT}\n"
                f"所属文档：{file_title}\n"
                f"图表上下文：{img_context or '无额外上下文'}"
            )
            response = client.chat.completions.create(
                model=self._get_vl_model(),
                messages=[
                    {"role": "system", "content": CHART_VLM_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_data}"}},
                        ],
                    },
                ],
                max_tokens=512,
            )
            summary = (response.choices[0].message.content or "").strip()
            return summary or "金融文档插图"
        except Exception as e:
            self.logger.warning("VLM 解析图表失败 (%s)，使用兜底描述: %s", img_path.name, e)
            return "金融文档插图"

    def _upload_image_sync(self, doc_id: str, img_path: Path) -> str:
        bucket = self._get_minio_bucket()
        object_name = f"images/{doc_id}/{img_path.name}"
        try:
            client = self._minio_client
            if client is None:
                from financial_rag.utils.client.storage_clients import StorageClients

                client = StorageClients.get_minio_client()
            client.fput_object(bucket, object_name, str(img_path))
            return f"{self._get_minio_base_url()}/{bucket}/{object_name}"
        except Exception as e:
            self.logger.warning("上传图片至 MinIO 失败 (%s)，保留本地路径: %s", img_path.name, e)
            return str(img_path)

    async def _process_one_image(
        self,
        ref: _ImageRef,
        doc_id: str,
        file_title: str,
    ) -> Tuple[str, str, str]:
        async with _VLM_SEMAPHORE:
            summary, remote_url = await asyncio.gather(
                asyncio.to_thread(self._call_vlm_sync, ref.local_path, file_title, ref.surrounding_context),
                asyncio.to_thread(self._upload_image_sync, doc_id, ref.local_path),
            )
        return ref.name, summary, remote_url

    @staticmethod
    def _replace_images_in_md(
        md_content: str,
        summaries: Dict[str, str],
        remote_urls: Dict[str, str],
    ) -> str:
        def _repl(match: re.Match[str]) -> str:
            orig_path = match.group(2)
            img_name = Path(orig_path).name
            if img_name not in summaries:
                return match.group(0)
            summary = summaries[img_name].replace("\n", " ").strip()
            url = remote_urls.get(img_name, orig_path)
            if "无实质金融数据的装饰性图片" in summary:
                return f"![装饰性图片]({url})"
            return f"![{summary}]({url})\n\n> 【图表内容摘要】：{summary}\n"

        return _MD_IMAGE_RE.sub(_repl, md_content)

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        md_file_path = str(state.get("md_file_path") or "").strip()
        if not md_file_path:
            raise StateFieldError(self.name, "md_file_path", expected_type=str)

        md_path = Path(md_file_path)
        if not md_path.exists():
            raise FileProcessingError(f"Markdown 文件不存在: {md_path}", node_name=self.name)

        md_content = await asyncio.to_thread(md_path.read_text, encoding="utf-8")
        images_dir = md_path.parent / "images"
        refs = await asyncio.to_thread(_scan_referenced_images, md_content, images_dir)

        if not refs:
            self.logger.info("Markdown 未包含需解析的本地图片，直接透传路径: %s", md_path)
            return {"enriched_md_path": str(md_path)}

        doc_id = str(state.get("doc_id") or md_path.stem)
        file_title = str(state.get("file_name") or md_path.stem)
        results = await asyncio.gather(*(self._process_one_image(ref, doc_id, file_title) for ref in refs))

        summaries = {name: summary for name, summary, _ in results}
        remote_urls = {name: url for name, _, url in results}
        enriched_md = self._replace_images_in_md(md_content, summaries, remote_urls)

        work_dir = Path(str(state.get("work_dir") or md_path.parent))
        work_dir.mkdir(parents=True, exist_ok=True)
        enriched_path = work_dir / f"{md_path.stem}_enriched.md"
        try:
            await asyncio.to_thread(enriched_path.write_text, enriched_md, encoding="utf-8")
        except OSError as e:
            raise ImageProcessingError(f"写入富化 Markdown 失败: {e}", node_name=self.name, cause=e) from e

        self.logger.info("金融图表处理完成: 图片数=%d, 输出=%s", len(refs), enriched_path)
        return {"enriched_md_path": str(enriched_path)}
