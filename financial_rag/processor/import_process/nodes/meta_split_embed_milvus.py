"""非结构化文档导入核心异步节点集（T-09）。

包含四个全异步、严格遵循 Claim-Check 的核心节点：
1. `MetadataTagNode` (`metadata_tag_node`):
   - 读取前文样本，使用 `DocMetadataOutput` 异步抽取泛化金融元数据；
   - 尊重用户显式选择的非 `auto` 文档分类，并提供正则降级兜底。
2. `TableSummaryAndSplitNode` (`table_summary_and_split_node`):
   - 调用 `tools/doc_splitter.py` 执行表格不切断 + 父子切分；
   - 为完整表格并发生成 150~300 字检索摘要（失败自动降级确定性摘要）；
   - 完整父块/原表经 `asyncio.to_thread` 直写 MongoDB `parent_docs`，子块写 `chunks.jsonl`。
3. `BgeEmbeddingNode` (`bge_embedding_node`):
   - 流式分批（batch=32）读取 `chunks.jsonl`，在全局 `asyncio.Semaphore(2)` + `asyncio.to_thread` 下
     调用 BGE-M3 生成 Dense + Sparse 向量，落盘 `vectors.jsonl`。
4. `ImportMilvusNode` (`import_milvus_node`):
   - 读取 `vectors.jsonl`，经 `to_thread` 调用 `ensure_fin_chunks_collection()` + `upsert_doc_chunks(doc_id, rows)`
     按 `doc_id` 幂等替换写入（严禁 `drop_collection`）；
   - 更新 `fin_meta.doc_registry` 状态为 `completed`，完成后按配置清理 `work_dir`。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from langchain_core.messages import HumanMessage, SystemMessage

from financial_rag.core.exceptions import (
    DocumentSplitError,
    EmbeddingError,
    FileProcessingError,
    StateFieldError,
)
from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.import_process.state import ImportGraphState, cleanup_work_dir
from financial_rag.prompt.import_prompt import (
    METADATA_TAG_SYSTEM_PROMPT,
    TABLE_SUMMARY_SYSTEM_PROMPT,
    build_metadata_tag_prompt,
    build_table_summary_prompt,
)
from financial_rag.prompt.schemas import DocMetadataOutput, VALID_DOC_CATEGORIES
from financial_rag.storage.milvus_schema import ensure_fin_chunks_collection, upsert_doc_chunks
from financial_rag.storage.pg_repository import PGRepository
from financial_rag.tools.doc_splitter import (
    DocMetadataContext,
    TableBlock,
    build_fallback_table_summary,
    build_table_summary_chunk,
    split_document,
)

# 全局 CPU/GPU 推理并发保护信号量（对齐 docs/DESIGN.md §2.1 & AGENTS.md 红线 #1）
BGE_INFERENCE_SEMAPHORE = asyncio.Semaphore(2)
_TABLE_SUMMARY_SEMAPHORE = asyncio.Semaphore(4)

_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_STOCK_CODE_RE = re.compile(r"\b(\d{6}(?:\.(?:SH|SZ|BJ))?)\b", re.IGNORECASE)


def _fallback_extract_metadata(
    file_name: str,
    text_sample: str,
    requested_category: str = "auto",
) -> DocMetadataOutput:
    """当 LLM 不可用或结构化解析异常时的确定性元数据降级提取。"""
    combined = f"{file_name}\n{text_sample[:2000]}"

    if requested_category in VALID_DOC_CATEGORIES:
        category = requested_category
    elif any(k in combined for k in ("基金", "份额", "LOF", "ETF", "招募说明书")):
        category = "fund_doc"
    elif any(k in combined for k in ("管理办法", "监管", "规定", "准则", "办法", "条例")):
        category = "policy"
    elif any(k in combined for k in ("风险揭示", "适当性", "免责声明")):
        category = "risk_disclosure"
    elif any(k in combined for k in ("常见问题", "FAQ", "Q&A", "问答")):
        category = "faq"
    else:
        category = "financial_report"

    entity_type_map = {
        "financial_report": "company",
        "fund_doc": "fund",
        "policy": "policy",
        "faq": "general",
        "risk_disclosure": "general",
    }
    entity_type = entity_type_map[category]

    years = sorted({int(y) for y in _YEAR_RE.findall(combined) if 1995 <= int(y) <= 2035})
    name_years = [int(y) for y in _YEAR_RE.findall(file_name) if 1995 <= int(y) <= 2035]
    report_year = max(name_years) if name_years else (max(years) if years else 0)

    code_match = _STOCK_CODE_RE.search(combined)
    entity_code = code_match.group(1).upper() if code_match and entity_type in ("company", "fund") else ""
    entity_name = Path(file_name).stem.strip()

    return DocMetadataOutput(
        doc_category=category,  # type: ignore[arg-type]
        entity_type=entity_type,  # type: ignore[arg-type]
        entity_code=entity_code,
        entity_name=entity_name,
        report_year=report_year,
        covered_years=years,
    )


class MetadataTagNode(BaseNode):
    """文档级泛化金融元数据抽取节点（置于切分之前）。"""

    name: str = "metadata_tag_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        llm: Optional[Any] = None,
    ) -> None:
        super().__init__(config=config)
        self._llm = llm

    def _get_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from financial_rag.utils.client.ai_clients import AIClients

        return AIClients.get_llm_openai(response_format=False)

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        md_path_str = str(state.get("enriched_md_path") or state.get("md_file_path") or "").strip()
        if not md_path_str:
            raise StateFieldError(self.name, "enriched_md_path/md_file_path", expected_type=str)

        md_path = Path(md_path_str)
        if not md_path.exists():
            raise FileProcessingError(f"Markdown 文件不存在: {md_path}", node_name=self.name)

        def _read_sample() -> str:
            with open(md_path, "r", encoding="utf-8") as fh:
                return fh.read(8000)

        text_sample = await asyncio.to_thread(_read_sample)
        file_name = str(state.get("file_name") or md_path.name)
        requested_category = str(state.get("requested_category") or "auto").strip().lower()

        meta: Optional[DocMetadataOutput] = None
        try:
            llm = self._get_llm()
            structured_llm = llm.with_structured_output(DocMetadataOutput)
            user_prompt = build_metadata_tag_prompt(
                file_name=file_name,
                text_sample=text_sample,
                requested_category=requested_category,
            )
            raw_meta = await structured_llm.ainvoke(
                [
                    SystemMessage(content=METADATA_TAG_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            meta = raw_meta if isinstance(raw_meta, DocMetadataOutput) else DocMetadataOutput.model_validate(raw_meta)
        except Exception as e:
            self.logger.warning("LLM 元数据抽取失败，启用确定性规则降级 (%s): %s", file_name, e)
            meta = _fallback_extract_metadata(file_name, text_sample, requested_category)

        # 若用户上传时显式指定了非 auto 有效分类，强制尊重用户选择
        final_category = (
            requested_category if requested_category in VALID_DOC_CATEGORIES else meta.doc_category
        )

        self.logger.info(
            "元数据抽取完成: category=%s, entity=%s(%s), year=%s, covered=%s",
            final_category,
            meta.entity_name,
            meta.entity_code,
            meta.report_year,
            meta.covered_years,
        )
        return {
            "doc_category": final_category,
            "entity_type": meta.entity_type,
            "entity_code": meta.entity_code,
            "entity_name": meta.entity_name,
            "report_year": meta.report_year,
            "covered_years": list(meta.covered_years),
        }


class TableSummaryAndSplitNode(BaseNode):
    """统一切分 + 完整表格摘要节点（父块/原表直写 MongoDB，子块落盘 JSONL）。"""

    name: str = "table_summary_and_split_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        llm: Optional[Any] = None,
        upsert_parents_fn: Optional[Callable[[List[Dict[str, Any]]], int]] = None,
    ) -> None:
        super().__init__(config=config)
        self._llm = llm
        self._upsert_parents_fn = upsert_parents_fn

    def _get_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from financial_rag.utils.client.ai_clients import AIClients

        return AIClients.get_llm_openai(response_format=False)

    async def _summarize_one_table(
        self,
        table_block: TableBlock,
        metadata: DocMetadataContext,
    ) -> str:
        fallback = build_fallback_table_summary(table_block, metadata)
        try:
            llm = self._get_llm()
            # 传入完整表格（若极端超大则截取前 12000 字用于生成摘要，绝不影响 MongoDB 中的完整原表）
            table_for_prompt = table_block.raw_content[:12000]
            prompt = build_table_summary_prompt(
                table_for_prompt,
                entity_name=metadata.entity_name,
                report_year=metadata.report_year,
                section_title=table_block.section_title,
                doc_category=metadata.doc_category,
            )
            async with _TABLE_SUMMARY_SEMAPHORE:
                resp = await llm.ainvoke(
                    [
                        SystemMessage(content=TABLE_SUMMARY_SYSTEM_PROMPT),
                        HumanMessage(content=prompt),
                    ]
                )
            content = getattr(resp, "content", resp)
            summary = str(content or "").strip()
            return summary if summary else fallback
        except Exception as e:
            self.logger.warning(
                "表格 LLM 摘要失败 (parent_id=%s)，使用确定性兜底摘要: %s",
                table_block.parent_id,
                e,
            )
            return fallback

    @staticmethod
    def _write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for item in records:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        md_path_str = str(state.get("enriched_md_path") or state.get("md_file_path") or "").strip()
        if not md_path_str:
            raise StateFieldError(self.name, "enriched_md_path/md_file_path", expected_type=str)

        md_path = Path(md_path_str)
        if not md_path.exists():
            raise FileProcessingError(f"Markdown 文件不存在: {md_path}", node_name=self.name)

        doc_id = str(state.get("doc_id") or "").strip()
        if not doc_id:
            raise StateFieldError(self.name, "doc_id", expected_type=str)

        md_content = await asyncio.to_thread(md_path.read_text, encoding="utf-8")
        metadata = DocMetadataContext(
            doc_id=doc_id,
            source_file=str(state.get("file_name") or md_path.name),
            doc_category=str(state.get("doc_category") or "financial_report"),
            entity_type=str(state.get("entity_type") or "general"),
            entity_code=str(state.get("entity_code") or ""),
            entity_name=str(state.get("entity_name") or ""),
            report_year=int(state.get("report_year") or 0),
            covered_years=[int(y) for y in (state.get("covered_years") or [])],
        )

        orig_md = str(state.get("md_file_path") or "").strip()
        mineru_md_path = Path(orig_md) if orig_md else md_path

        split_result = await asyncio.to_thread(
            split_document,
            md_content,
            metadata,
            mineru_md_path=mineru_md_path,
            include_fallback_table_chunks=False,
        )

        # 为所有完整表格并发生成检索摘要子块
        all_chunks: List[Dict[str, Any]] = list(split_result.child_chunks)
        if split_result.table_blocks:
            summaries = await asyncio.gather(
                *(self._summarize_one_table(tb, metadata) for tb in split_result.table_blocks)
            )
            for idx, (tb, summary_text) in enumerate(zip(split_result.table_blocks, summaries), start=1):
                all_chunks.append(
                    build_table_summary_chunk(
                        tb,
                        summary_text,
                        metadata=metadata,
                        chunk_index=idx,
                    )
                )

        if not all_chunks:
            raise DocumentSplitError("切分后未产生任何有效子块", node_name=self.name)

        # 完整父块与未切断原表直写 MongoDB parent_docs
        if self._upsert_parents_fn is not None:
            upsert_fn = self._upsert_parents_fn
        else:
            from financial_rag.utils.docstore_util import upsert_parent_docs

            upsert_fn = upsert_parent_docs
        await asyncio.to_thread(upsert_fn, split_result.parent_docs)

        # 子块以 JSONL 流式工件落盘（Claim-Check，严禁写入 State）
        work_dir = Path(str(state.get("work_dir") or md_path.parent))
        chunks_jsonl_path = work_dir / "chunks.jsonl"
        await asyncio.to_thread(self._write_jsonl, chunks_jsonl_path, all_chunks)

        self.logger.info(
            "父子切分与表格摘要落盘完成: doc_id=%s, parents=%d, tables=%d, chunks=%d",
            doc_id,
            len(split_result.parent_docs),
            len(split_result.table_blocks),
            len(all_chunks),
        )
        return {
            "chunks_jsonl_path": str(chunks_jsonl_path),
            "parent_count": len(split_result.parent_docs),
            "chunk_count": len(all_chunks),
        }


def _iter_jsonl_batches(path: Path, batch_size: int) -> Iterator[List[Dict[str, Any]]]:
    batch: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            batch.append(json.loads(stripped))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


class BgeEmbeddingNode(BaseNode):
    """BGE-M3 分批异步混合向量化节点（Dense + Sparse，受全局信号量限流）。"""

    name: str = "bge_embedding_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        bge_model: Optional[Any] = None,
        embed_fn: Optional[Callable[[List[str]], Dict[str, List[Any]]]] = None,
        batch_size: int = 32,
    ) -> None:
        super().__init__(config=config)
        self._bge_model = bge_model
        self._embed_fn = embed_fn
        self._batch_size = max(1, int(batch_size))

    def _encode_batch_sync(self, texts: List[str]) -> Dict[str, List[Any]]:
        if self._embed_fn is not None:
            return self._embed_fn(texts)
        from financial_rag.utils.embedding_util import generate_bge_m3_hybrid_vectors

        model = self._bge_model
        if model is None:
            from financial_rag.utils.client.ai_clients import AIClients

            model = AIClients.get_bge_m3_client()
        return generate_bge_m3_hybrid_vectors(model, texts, is_query=False)

    @staticmethod
    def _build_embedding_text(chunk: Dict[str, Any]) -> str:
        content = str(chunk.get("content") or "").strip()
        entity = str(chunk.get("entity_name") or "").strip()
        section = str(chunk.get("section_title") or "").strip()
        prefix_parts = [p for p in (entity, section) if p and p not in content[:120]]
        if prefix_parts:
            return f"{' | '.join(prefix_parts)}\n{content}"
        return content

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        chunks_jsonl_path = str(state.get("chunks_jsonl_path") or "").strip()
        if not chunks_jsonl_path:
            raise StateFieldError(self.name, "chunks_jsonl_path", expected_type=str)

        in_path = Path(chunks_jsonl_path)
        if not in_path.exists():
            raise FileProcessingError(f"子块 JSONL 文件不存在: {in_path}", node_name=self.name)

        work_dir = Path(str(state.get("work_dir") or in_path.parent))
        vectors_path = work_dir / "vectors.jsonl"
        vectors_path.parent.mkdir(parents=True, exist_ok=True)

        # 读取批次并逐批推理、流式写出 vectors.jsonl，避免整文档向量常驻内存
        batches = await asyncio.to_thread(lambda: list(_iter_jsonl_batches(in_path, self._batch_size)))
        if not batches:
            raise EmbeddingError("chunks.jsonl 为空，无可向量化切片", node_name=self.name)

        def _clear_out() -> None:
            vectors_path.write_text("", encoding="utf-8")

        def _append_batch(rows: Sequence[Dict[str, Any]]) -> None:
            with open(vectors_path, "a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        await asyncio.to_thread(_clear_out)
        total_embedded = 0

        for batch in batches:
            texts = [self._build_embedding_text(c) for c in batch]
            try:
                async with BGE_INFERENCE_SEMAPHORE:
                    vec_result = await asyncio.to_thread(self._encode_batch_sync, texts)
            except Exception as e:
                raise EmbeddingError(f"BGE-M3 批量向量化失败: {e}", node_name=self.name, cause=e) from e

            dense_list = vec_result.get("dense") or []
            sparse_list = vec_result.get("sparse") or []
            if len(dense_list) != len(batch) or len(sparse_list) != len(batch):
                raise EmbeddingError(
                    f"向量返回条数不匹配: chunks={len(batch)}, dense={len(dense_list)}, sparse={len(sparse_list)}",
                    node_name=self.name,
                )

            enriched_batch: List[Dict[str, Any]] = []
            for chunk, dense_vec, sparse_vec in zip(batch, dense_list, sparse_list):
                enriched_batch.append(
                    {
                        **chunk,
                        "dense_vector": dense_vec,
                        "sparse_vector": {int(k): float(v) for k, v in sparse_vec.items()},
                    }
                )
            await asyncio.to_thread(_append_batch, enriched_batch)
            total_embedded += len(enriched_batch)

        self.logger.info("BGE-M3 混合向量化完成: count=%d, artifact=%s", total_embedded, vectors_path)
        return {"vectors_artifact_path": str(vectors_path)}


class ImportMilvusNode(BaseNode):
    """Milvus 2.5 按 doc_id 幂等写入与注册表状态落盘节点（严禁 drop_collection）。"""

    name: str = "import_milvus_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        milvus_client: Optional[Any] = None,
        pg_repo: Optional[PGRepository] = None,
        collection_name: Optional[str] = None,
        insert_batch_size: int = 128,
    ) -> None:
        super().__init__(config=config)
        self._milvus_client = milvus_client
        self._pg_repo = pg_repo
        self._collection_name = collection_name
        self._insert_batch_size = insert_batch_size

    def _get_pg_repo(self) -> PGRepository:
        return self._pg_repo if self._pg_repo is not None else PGRepository()

    @staticmethod
    def _load_vector_rows(path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                # JSON 反序列化会将 sparse_vector 的 int key 转为 str，此处还原为 int 键
                if isinstance(item.get("sparse_vector"), dict):
                    item["sparse_vector"] = {int(k): float(v) for k, v in item["sparse_vector"].items()}
                rows.append(item)
        return rows

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        doc_id = str(state.get("doc_id") or "").strip()
        vectors_path_str = str(state.get("vectors_artifact_path") or "").strip()
        if not doc_id:
            raise StateFieldError(self.name, "doc_id", expected_type=str)
        if not vectors_path_str:
            raise StateFieldError(self.name, "vectors_artifact_path", expected_type=str)

        vectors_path = Path(vectors_path_str)
        if not vectors_path.exists():
            raise FileProcessingError(f"向量工件文件不存在: {vectors_path}", node_name=self.name)

        work_dir = str(state.get("work_dir") or "")
        pg_repo = self._get_pg_repo()
        succeeded = False

        try:
            rows = await asyncio.to_thread(self._load_vector_rows, vectors_path)
            if not rows:
                raise FileProcessingError("vectors.jsonl 为空，无切片可写入 Milvus", node_name=self.name)

            # 1. 幂等确保集合已创建并加载（严禁 drop_collection）
            await asyncio.to_thread(
                ensure_fin_chunks_collection,
                self._milvus_client,
                self._collection_name,
            )

            # 2. 按 doc_id 先 delete 再 insert
            inserted_count = await asyncio.to_thread(
                upsert_doc_chunks,
                doc_id,
                rows,
                self._milvus_client,
                self._collection_name,
                batch_size=self._insert_batch_size,
            )

            # 3. 更新 PostgreSQL fin_meta.doc_registry 元数据与 completed 状态
            await asyncio.to_thread(
                pg_repo.update_doc_status,
                doc_id,
                "completed",
                chunk_count=inserted_count,
                parent_count=int(state.get("parent_count") or 0),
                error_message="",
                doc_category=state.get("doc_category"),
                entity_type=state.get("entity_type"),
                entity_code=state.get("entity_code"),
                entity_name=state.get("entity_name"),
                report_year=state.get("report_year"),
                covered_years=state.get("covered_years"),
            )
            succeeded = True
            self.logger.info("Milvus 幂等入库与文档注册完成: doc_id=%s, chunks=%d", doc_id, inserted_count)
            return {
                "chunk_count": inserted_count,
                "status": "completed",
            }
        except Exception as e:
            # 失败时记录状态并保留临时目录现场便于排查
            try:
                await asyncio.to_thread(
                    pg_repo.update_doc_status,
                    doc_id,
                    "failed",
                    error_message=str(e),
                )
            except Exception:
                pass
            raise
        finally:
            if succeeded and work_dir:
                await asyncio.to_thread(cleanup_work_dir, work_dir)
