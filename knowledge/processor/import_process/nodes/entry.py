import json
from pathlib import Path
from textwrap import indent

from gradio_client import file
from pydantic import ValidationError

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.state import ImportGraphState, create_default_state


class EntryNode(BaseNode):
    """入口节点"""
    # 入口节点的主要作用就是判断文件的后缀 为后续的条件边做准备 然后做一些路径的设置的state的初始化
    name:str = "entry_node"

    def process(self, state:ImportGraphState) -> ImportGraphState|dict:

        import_file_path = state.get("import_file_path")
        file_dir = state.get("file_dir")

        if not import_file_path:
            raise ValidationError("文件的路径为空",self.name)
        # 将路径字符串转为path对象能 方便的进行主题提取以及后缀提取
        import_file_path_obj = Path(import_file_path)

        file_extension = import_file_path_obj.suffix #获取后缀

        if file_extension == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif file_extension == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise ValidationError("不支持的文件类型",self.name)

        # 获取文件标题
        file_name = import_file_path_obj.stem
        state["file_title"] = file_name

        if not file_dir:
            file_dir = import_file_path_obj.parent
            state["file_dir"] = file_dir
        print("我是entry,我被调用执行过了")

        return state

# if __name__ == "__main__":
#     setup_logging()

#     state = create_default_state(
#         import_file_path="E:/atguigu_project/shopkeeper_brain/doc/万用表RS-12的使用.pdf",
#         file_dir="E:/atguigu_project/temp_dir"
#     )
#     entry_node = EntryNode()
#     # final_state = entry_node.process(state)
#     # 这里可以直接进行调用 由于定义的节点 继承了basemodel
#     final_state = entry_node(state)

#     print(json.dumps(final_state,indent=4,ensure_ascii=False))
