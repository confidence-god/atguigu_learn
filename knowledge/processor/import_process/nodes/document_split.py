import json
import os
import re
from typing import Any

from pydantic import ValidationError

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.utils.markdown_util import MarkdownTableLinearizer
# 需要导入 langchain 中的文档切分库
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentSplitNode(BaseNode):
    """切分文档节点"""

    name: str = "document_splite_node"

    def process(self, state: ImportGraphState) -> ImportGraphState | dict:
        # 数据校验 对传入的数据进行校验练习
        md_content, file_title, max_content_length, min_content_length = self._validate_get_input(state)

        # 标题切分(粗切)
        sections: list[dict[str, str]] = self._spliter_by_title(md_content, file_title)

        # 长切短合 在切分前要对表格进行处理
        final_sections: list[dict[str, str]] = self.split_and_merge(sections, max_content_length, min_content_length)

        final_chunks = self._assemble_sections(final_sections)

        # 5. 回填
        self.fill_state(state, final_chunks)

        # 6. 日志统计
        self._log_summary(md_content, final_chunks, max_content_length)

        # 7. 备份
        self._backup_chunks(state, final_chunks)

        return state

    def _validate_get_input(self, state: ImportGraphState) -> tuple[str, str, int, int]:
        """
        本方法的目的 校验state中的数据是否存在并且取出 供给后续的函数调用
        """
        md_content = state.get("md_content")
        if not md_content:
            raise ValidationError("md_content is required")
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        file_title = state.get("file_title")
        if not file_title:
            raise ValidationError("file_title is required")

        max_content_length = self.config.max_content_length
        min_content_length = self.config.min_content_length
        if (
            not max_content_length
            or not min_content_length
            or max_content_length <= 0
            or min_content_length <= 0
            or max_content_length <= min_content_length
        ):
            raise ValidationError("max_content_length 和 min_content_length 参数不合法")

        return md_content, file_title, max_content_length, min_content_length

    def _spliter_by_title(self, md_content: str, file_title: str) -> list[dict[str, str]]:
        """
            标题切分(粗切)
            本函数目标:对已有的new_md文档内容进行按照章节进行切分
                      为后续的文档切分做准备 同样它保证了代码块的完整
        """
        in_fence = False
        sections: list[dict[str, Any]] = []
        lines = md_content.split("\n")
        pattern = re.compile(r"^\s*(#{1,6})\s+(.*)")

        body_lines: list[str] = []
        current_title = ""
        current_level = 0
        hierarchy = [""] * 7

        def _flush():
            nonlocal current_title, current_level, body_lines
            if not current_title and not body_lines:
                return

            parent_title = ""
            # parent_title 需要取“上一级标题”，不能取当前标题本身
            # 例如当前是 H2，父标题应为 H1，而不是 H2 自己
            for i in range(current_level - 1, 0, -1):
                if hierarchy[i]:
                    parent_title = hierarchy[i]
                    break
            if not parent_title:
                
                parent_title = current_title if current_title else file_title

            sections.append({
                "title": current_title if current_title else parent_title,
                "parent_title": parent_title,
                "body": "\n".join(body_lines).strip("\n"),
                "file_title": file_title,
            })
            body_lines = []
            current_title = ""
            current_level = 0

        for line in lines:
            if line.strip().startswith("```") or line.strip().startswith("~~~"):
                in_fence = not in_fence
                if in_fence:
                    body_lines.append(line)
                continue

            if in_fence:
                body_lines.append(line)
                continue

            match = pattern.match(line)
            if match:
                if current_title or body_lines:
                    _flush()
                current_level = len(match.group(1))
                current_title = match.group(2).strip()
                hierarchy[current_level] = current_title
                for i in range(current_level + 1, 7):
                    hierarchy[i] = ""
            else:
                body_lines.append(line)

        if current_title or body_lines:
            _flush()

        return sections

    def split_and_merge(self, sections: list[dict[str, str]], max_content_length: int, min_content_length: int):
        """
        本函数思路:
        在获取上个函数处理后的章节段落list后 目前需要对list按照最大最小限制进行切分
        首先进行长切 要对表格进行考虑 将表格进行转换 可以调用markdownsplit工具类进行切分
        在长切后进行短合 思想如果某一个章节小于最小限制则进行添加 直到实现大于最小限制
        不进行考虑添加后长度是否过长的问题(可以自己进行添加)
        注意: 在长切后将切分后的都存入一个当前的current_sectionlist 然后为后续短合做准备
        """
        current_sections: list[dict[str, str]] = []
        for section in sections:
            split_sections = self.split_long_section(section, max_content_length)
            current_sections.extend(split_sections)

        final_sections = self.merge_short_section(current_sections, min_content_length, max_content_length)
        return final_sections

    def split_long_section(self, section, max_content_length) -> list[dict[str, Any]]:
        """
         长切 数据类型与上面一致 根据情况添加新字段part
        """
        title = section.get("title")
        body = section.get("body") or ""
        parent_title = section.get("parent_title")
        file_title = section.get("file_title")

        if "<table>" in body:
            body = MarkdownTableLinearizer.process(body)
            section["body"] = body

        title_prefix = f"{title}\n\n"
        MAX_TITLE_LENGTH = 50
        if len(title_prefix) > MAX_TITLE_LENGTH:
            self.logger.warning(f"检测文件{file_title}对应{title}长度过长")
            title_prefix = f"{str(title)[:50]}\n\n"

        total_length = len(body) + len(title_prefix)
        if total_length <= max_content_length:
            return [section]

        if max_content_length - len(title_prefix) <= 0:
            return [section]

        chunk_size = max(1, max_content_length - len(title_prefix))
        spliter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            separators=["\n\n", "\n", "。", "!", "？", "；"],
            chunk_overlap=0,
            keep_separator=False,
        )
        texts: list[str] = spliter.split_text(body)

        if len(texts) <= 1:
            return [section]

        sub_sections = []
        for index, text in enumerate(texts):
            sub_sections.append({
                "title": title,
                "parent_title": parent_title,
                "file_title": file_title,
                "body": text,
                "part": index + 1,
            })
        return sub_sections

    def merge_short_section(self, current_sections,min_content_length: int, max_content_length: int):
    # 空列表直接返回，避免取下标报错
        if len(current_sections) == 0:
            return []
        # ---------- 第 1 步：把短段按 (file_title, parent_title) 分组 ----------
        short_groups = {}   # key -> [下标, 下标, ...]
        for index, section in enumerate(current_sections):
            # 长切子片受保护，不参与合并
            if "part" in section:
                continue
            body = section.get("body")
            if body is None:
                body = ""
            if len(body) >= min_content_length:
                continue
            key = (section.get("file_title"), section.get("parent_title"))
            if key not in short_groups:
                short_groups[key] = []
            short_groups[key].append(index)

        # ---------- 第 2 步：每组打包成合并段 ----------
        merged_at = {}        # 锚点下标 -> 合并段
        skip_indexes = set()  # 已被合并段收走的非锚点下标

        for key, member_indexes in short_groups.items():
            if len(member_indexes) < 2:
                continue  # 孤儿短段，原样保留
            file_title = key[0]
            parent_title = key[1]

            # 合并段组装后还要加上父标题前缀，先算 body 可用长度
            body_cap = max_content_length - len(parent_title) - 2
            if body_cap <= 0:
                body_cap = max_content_length

            # 先把每段拼成 "自己的标题\n自己的body"
            pieces = {}
            for index in member_indexes:
                member = current_sections[index]
                piece = member.get("title")
                body_text = member.get("body")
                if body_text is None:
                    body_text = ""
                body_text = body_text.strip()
                if body_text:
                    piece = piece + "\n" + body_text
                pieces[index] = piece

            # 按顺序装箱：装下一段会超过 body_cap 就先封箱
            boxes = []
            box = []
            box_length = 0
            for index in member_indexes:
                piece_length = len(pieces[index])
                if len(box) == 0:
                    box = [index]
                    box_length = piece_length
                elif box_length + 2 + piece_length <= body_cap:
                    box.append(index)
                    box_length = box_length + 2 + piece_length
                else:
                    boxes.append(box)
                    box = [index]
                    box_length = piece_length
            if len(box) > 0:
                boxes.append(box)

            # 每箱生成一个合并段，挂在箱内第一段的位置上
            for box in boxes:
                if len(box) < 2:
                    continue  # 这一箱最后只剩一段，就让它原样通过
                merged_pieces = []
                for index in box:
                    merged_pieces.append(pieces[index])
                merged_section = {
                    "title": parent_title,
                    "parent_title": parent_title,
                    "file_title": file_title,
                    "body": "\n\n".join(merged_pieces),
                    "merged": True,
                }
                merged_at[box[0]] = merged_section
                for index in box[1:]:
                    skip_indexes.add(index)

        # ---------- 第 3 步：按原顺序输出 ----------
        final_sections = []
        for index, section in enumerate(current_sections):
            if index in merged_at:
                final_sections.append(merged_at[index])
            elif index in skip_indexes:
                continue
            else:
                final_sections.append(section)
        return final_sections

    def _assemble_sections(self, final_sections: list[dict[str, str]]) -> list[dict[str, str]]:
        final_chunks: list[dict[str, str]] = []
        for final_section in final_sections:
            title = final_section.get("title") or ""
            body = final_section.get("body") or ""
            assemble_chunk = {
                "title": title,
                "parent_title": final_section.get("parent_title"),
                "file_title": final_section.get("file_title"),
                "content": title.rstrip() + "\n\n" + body.lstrip(),
            }

            if "part" in final_section:
                assemble_chunk["part"] = final_section.get("part")

            final_chunks.append(assemble_chunk)
        return final_chunks

    def _log_summary(self, raw_content: str, chunks: list[dict], max_length: int):
        """输出切分统计信息"""
        self.log_step("step5", "输出统计")

        lines_count = raw_content.count("\n") + 1
        self.logger.info(f"原文档行数: {lines_count}")
        self.logger.info(f"最终切分章节数: {len(chunks)}")
        self.logger.info(f"最大切片长度: {max_length}")

        if chunks:
            self.logger.info("章节预览:")
            for i, sec in enumerate(chunks[:5]):
                title = sec.get("title", "")[:30]
                self.logger.info(f"  {i + 1}. {title}...")
            if len(chunks) > 5:
                self.logger.info(f"  ... 还有 {len(chunks) - 5} 个章节")

    def _backup_chunks(self, state: ImportGraphState, sections: list[dict]):
        """将切分结果备份到 JSON 文件"""
        self.log_step("step6", "备份切片")

        local_dir = state.get("file_dir", "")
        if not local_dir:
            self.logger.debug("未设置 file_dir，跳过备份")
            return

        try:
            os.makedirs(local_dir, exist_ok=True)
            output_path = os.path.join(local_dir, "chunks.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(sections, f, ensure_ascii=False, indent=2)
            self.logger.info(f"已备份到: {output_path}")
        except Exception as e:
            self.logger.warning(f"备份失败: {e}")

    def fill_state(self, state, final_chunks):
        state["chunks"] = final_chunks


if __name__ == "__main__":
    setup_logging()
    content = ""
    file_path = r"E:\atguigu_project\output\9bab4fa0-5823-402e-99c8-63f93636a875\hak180产品安全手册\auto\hak180产品安全手册.md"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    state = {
        "file_title": "hak180产品安全手册.md",
        "md_content": content,
        "file_dir": r"E:\atguigu_project\output\9bab4fa0-5823-402e-99c8-63f93636a875\hak180产品安全手册",
        "max_content_length":200, 
        "min_content_length":100
    }
    node = DocumentSplitNode()
    final_state = node(state)
    print(json.dumps(final_state, ensure_ascii=False, indent=4))
