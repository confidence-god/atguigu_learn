import json
from pathlib import Path
import subprocess
import time
from turtle import st

from dotenv import load_dotenv
from gradio_client import file
from pydantic import ValidationError
from regex import P

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.exceptions import FileProcessingError, PdfConversionError
from knowledge.processor.import_process.state import ImportGraphState, create_default_state


# mineru.exe -p "E:\atguigu_project\shopkeeper_brain\doc\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf" 
# -o "E:\atguigu_project\temp_dir" -b pipeline pdf转md的命令如上
# mineru-api --host 127.0.0.1 --port 8000 启动mineru的api

load_dotenv()

class PdfToMdNode(BaseNode):
    """pdf转为md node"""

    name:str = "pdf_to_node"

    # 大致分为三个步骤 1.思路首先检验传入的路径是否存在 
    # 2.使用模型对路径下的文档进行处理
    # 3.将处理后的md文件的路径针对于state进行更新
    def process(self, state:ImportGraphState) -> ImportGraphState|dict:
        # 1.对输入的路径进行校验 文件路径以及输出路径 
        import_file_path_obj,file_dir_obj = self._vailidate_state_inputs_path(state)

        code = self._execute_mineru(import_file_path_obj,file_dir_obj)
        if code != 0:
            raise PdfConversionError(f"mineru命令执行失败,退出码为{code}")
        
        # 3.获取md文档的路径,完整内容.
        md_path_obj = self._get_md_paths(import_file_path_obj,file_dir_obj)
        state["md_path"] = str(md_path_obj)

        return state

    def _vailidate_state_inputs_path(self,state) -> tuple[Path,Path]:
        """
        校验state中传入的路径是否为有效路径
        """
        import_file_path = state.get("import_file_path")

        if not import_file_path:
            raise ValidationError("参数的import_file_name不存在")

        # 将路径转为path对象进行后续的操作
        import_file_path_obj = Path(import_file_path)
        if not import_file_path_obj.exists():
            raise FileProcessingError(f"路径不存在:{str(import_file_path_obj)}")

        file_dir = state.get("file_dir")
        if not file_dir:
            file_dir = import_file_path_obj.parent #使用降级策略 如果filename不存在 则进行降级

        file_dir_obj = Path(file_dir)

        return import_file_path_obj,file_dir_obj # return默认可以返回 但是返回的格式是元组

    def _execute_mineru(self,import_file_path_obj,file_dir_obj) -> int:
        # 此方法的目的就是调用程序对指定的md文件进行处理 而当你在一个运行程序中运行另一种程序
        # 有两种方法 一种是 run() 一种是Pepon()创建子程序
        # 两者的区别是run得执行完才能进行后续操作 而Pepon可以实现即调用后两个程序同时执行
        start = time.time()

        process = subprocess.Popen(
            args = ["mineru","-p",str(import_file_path_obj),"-o",str(file_dir_obj),"--backend","pipeline"],
            stdout = subprocess.PIPE, # 这一步意味着将程序输出的结果不输出到控制台 反而传递到主程序中
            stderr= subprocess.STDOUT, # 这一步的作用是将错误的结果进行合并到上面的通道中两者一起输出
            encoding="UTF-8",
            bufsize=1,
            errors="replace",
            text=True
        )
        #调用日志后 进行对日志结果进行判断

        for line in process.stdout:
            print(f"minern命令输出日志:{line.rstrip()}")

        code = process.wait()

        end = time.time()
        if code != 0:
            self.logger.error(f"maineru命令执行失败,退出码为:{code}")
        else:
            self.logger.info(f"mainreu命令执行成功,退出码为{code},耗时:{end-start:2f}秒")

        return code


    def _get_md_paths(self,import_file_path_obj,file_dir_obj):
        # 此方法的作用就是将生成处的md路径进行提取并返回
        file_title = import_file_path_obj.stem
        md_path_obj = Path(f"{file_dir_obj}/{file_title}/auto/{file_title}.md")
        return md_path_obj

# if __name__ == "__main__":

#     setup_logging()
#     state = create_default_state(
#         import_file_path=r"E:\atguigu_project\shopkeeper_brain\doc\hak180产品安全手册.pdf",
#         file_dir=r"E:\atguigu_project\temp_dir",
#     )
#     testnode = PdfToMdNode()
#     final = testnode(state)
#     print(json.dumps(final, ensure_ascii=False, indent=4))

"""
    {
    "task_id": "",
    "is_pdf_read_enabled": false,
    "is_md_read_enabled": false,
    "file_dir": "E:\\atguigu_project\\temp_dir",
    "import_file_path": "E:\\atguigu_project\\shopkeeper_brain\\doc\\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf",
    "pdf_path": "",
    "md_path": "E:\\atguigu_project\\temp_dir\\H3C LA2608室内无线网关 用户手册-6W100-整本手册\\auto\\H3C LA2608室内无线网关用户手册-6W100-整本手册.md",
    "file_title": "",
    "md_content": "",
    "chunks": [],
    "item_name": ""
}
"""
