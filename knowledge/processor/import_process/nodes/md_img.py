from ast import pattern
from collections import deque
from email.mime import image
from json import load
import json
import logging
import os
from os import path
from pathlib import Path
import re
import time
from tkinter import image_names
from turtle import pos
from typing import final

from attr import dataclass
from huggingface_hub import request_space_hardware
from numpy import imag
from openai import OpenAI
from ray import remote
from sympy import im

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.exceptions import FileProcessingError, ImageProcessingError, StateFieldError
from knowledge.processor.import_process.state import ImportGraphState
from langchain_openai import ChatOpenAI
import base64
from dotenv import load_dotenv
import os

from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients

load_dotenv()
#     def testmodel(self):
#         llm = ChatOpenAI(
#             model = "qwen3.8-omni-flash"
#             api_key=os.getenv("DASHSCOPE_API_KEY"),
#             base_url=os.getenv("DASHSCOPE_BASE_url")
#         )
@dataclass
class ImageContext:
    titel : str
    pre_text:str
    post_text:str
@dataclass
class ImageInfo:
    name: str 
    path: str
    context:ImageContext

class MdFileHandler:
    """
    本类的作用主要是接受state中传入的md路径 并且检测是否存在
    由于下一个节点需要对上下文进行处理 所以本节点需要处理获得md文档的全文 以及图片文件的路径 以及md文件的路径
    最终返回三个值md的文件路径 md文档的内容 图片的路径列表
    
    """
    def __init__(self,logger:str,name:str):
        self.logger = logger
        self.name = name

    def read_md(self,state:ImportGraphState) -> tuple[str,Path,Path]:
        """
        读取MD文件内容,并做数据校验.
        :param state:
            md_path:转换后Markdown
        """
        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(self.name,"md_path",expected_type=str,message="md_path 缺失或无效")

        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            raise FileProcessingError(f"{md_path}路径不存在")
        with open(md_path,"r",encoding="utf-8") as f:
            md_content = f.read()

        image_path_obj = md_path_obj.parent/"images"

        return md_content,md_path_obj,image_path_obj

    def backup(self,md_path_obj:Path,new_md_content:str) -> str:
        self.logger.info("备份新文件")
        # with_name的作用是针对于一个path对象 然后重新生成一个文件名
        new_file_path = md_path_obj.with_name(
            f"{md_path_obj.stem}_new{md_path_obj.suffix}"
        )
        try:
            with open(new_file_path,"w",encoding="utf-8") as f:
                f.write(new_md_content)
            self.logger.info(f"处理后的文件已经备份到{new_file_path}")
        except IOError as e:
            self.logger.error(f"写入新文件失败{new_file_path}:{e}")
            raise ImageProcessingError(
                f"文件写入失败{e}",node_name="md_img_node"
            )
        return str(new_file_path)


class ImageScanner:
    """
    目的: 为后续的节点传递上下文标题 以及对应的图片列表 图片路径 也就是可以传递上方约束的对象
    输入: md文档内容 以及图片父文件夹 以及最大上下文大小 以及文件格式约束
    输出: 对象
    """
    def __init__(self,logger:str,name:str):
        self.logger = logger
        self.name = name
    def scan_img_dir(self,md_content:str,image_path_obj:Path,image_extentsions:set[str],
                     image_content_length:int) -> list[ImageInfo]:
        image_info_list:list[ImageInfo] = []
        # 对文件夹中的照片进行处理并且尝试封装为对象
        for img_path_obj in image_path_obj.iterdir():
            if img_path_obj.is_dir(): #如果存在子目录的话进行跳出
                continue
            if img_path_obj.suffix not in image_extentsions:
                continue

            ctx = self._find_context(md_content,img_path_obj.name,image_content_length) #上下文函数调用
            # ctx的作用是将md文本传入 以及将图片路径传入获取上下文 如果上下文为空 则说明没有找到
            if ctx is None:
                self.logger.warning(f"在MD中没有找到图片的引用,上下文为None可能为表格图片")
                continue
            imageInfo = ImageInfo(
                name=Path(img_path_obj).name,
                path=str(img_path_obj),
                context = ctx
            )
            image_info_list.append(imageInfo)
        return image_info_list

    def _find_context(self,md_context:str,image_name:str,image_content_length:int = 200) -> ImageContext|None:
        # 这里将整个content文本转为了 列表每一行为列表中的一个
        lines: list[str] = md_context.split("\n")
        pattern = re.compile(r"!\[.*?\]\(.*?"+re.escape(image_name)+".*?\)") #re.complie 将字符串转为正则表达式

        # 正则表达式后 选中了图片行 然后开始选取标题(前后标题) -> 选中标题后 结合图片位置 推出上下文
        for line_index,line in enumerate(lines):
            if not pattern.search(line):
                continue
            # 目前能选到默认就是不被跳过
            pre_title,pre_title_index = self._find_heading_above(lines,line_index)
            # 上文内容为 上个标题到图片的索引
            pre_content_lines: list[str] = lines[pre_title_index + 1: line_index]
            pre_text = self._extract_limited_context(pre_content_lines,image_content_length,
                                                     direction="front")

            post_title_index = self._find_heading_below(lines,line_index)
            post_content_lines: list[str] = lines[line_index + 1: post_title_index]
            # 获得最终的下文
            post_text = self._extract_limited_context(post_content_lines,image_content_length,
                                                      direction ="end")
            image_context = ImageContext(
                titel=pre_title,
                pre_text=pre_text,
                post_text=post_text
            )
            
            return ImageContext(
                titel=pre_title,
                pre_text=pre_text,
                post_text=post_text
            )


    def _find_heading_above(self,lines:list[str],line_index:str) -> tuple[str,int]:
        """
        找到向上最近的标题以及标题索引
        """
        for i in range(line_index,-1,-1): #倒叙进行查找
            if re.match(r"^#{1,6}\s+",lines[i]):
                return lines[i],i
        return "", -1

    def _find_heading_below(self,lines:list[str],line_index:str) -> tuple[str,int]:
        for i in range(line_index,len(lines),1):
            if re.match(r"^#{1,6}\s+",lines[i]):
                return i
        return len(lines) #不需要标题
    # 依据标题以及列表对合适的上下文进行切割
    def _extract_limited_context(self, context_lines: list[str], img_content_length: int, direction: str) -> str:
        """
        详细的切割原理:
        按照段落为块进行添加 核心分为两个list分别为段落块以及总长度块 
        区分段落和总长度采用上下是否有空白以及是否出现图片 
        若总长度超过200则不进行添加
        """
        current_paragraph:list[str] = [] #当前段落列表
        paragraphs:list[str] = []# 上下文总长度
        # 这里最终的结果是尝试将每个段落都加到 pargraphs上
        for line in context_lines:
            is_blank_line = not line.strip()
            is_other_image = re.match(r"!\[.*?\]\(.*?\)",line)
            if is_blank_line or is_other_image:
                if current_paragraph:
                    paragraphs.append("\n".join(current_paragraph))
                    current_paragraph = []
                continue
            current_paragraph.append(line)

        if current_paragraph:
            paragraphs.append("\n".join(current_paragraph))
        
        if direction == "front":  # 很巧妙的处理方法由于正序和逆序的差别只有两次旋转可以采用if来对其进行修改从而省去了编写两次
            paragraphs.reverse()
        total = 0
        selected:list[str] = []
        for para in paragraphs:
            if total + len(para) > img_content_length and selected:
                break
            selected.append(para)
            total+=len(para)

        if direction == "front": 
            # 第二次逆序 将C B A 恢复到正确的语义
            selected.reverse()

        return "\n\n".join(selected) #返回最终的段落 合规的
        

class VLMSummarizer:
    def __init__(self,logger:str,name:str):
        self.logger = logger
        self.name = name
    def summarize_all(self, image_info_list:list[ImageInfo], file_title:str, vl_model:str, requests_per_minute:int) -> dict[str,str]:
        """
        image_info_list 用于将上面的封装的图片对象进行提供
        file_title 用于给模型发送题目
        v1_model 说明使用的模型
        request 说明每分钟的频率限制
        return : dict[str,str]
        最终目标生成一个带有图片名称的dict 然后下一步针对于文件中进行修改 最终返回一个新的md文档
        """
        summaries:dict[str,str] = {}

        try:
            openai_client = AIClients.get_openai()
        except:
            self.logger.warning("获取VLM客户端失败,使用默认信息")

            for image_info in image_info_list:
                summaries[image_info.name] = "图片描述"
            return summaries
        # 新增限流机制 主要作用于模型调用 也就是_sumarize_one阶段
        request_timestamps:deque[float] = deque()
        for image_info in image_info_list: #info 将列表拆分为单个对象

            self._enforce_rate_limit(
                request_timestamps,requests_per_minute
            )
            summaries[image_info.name] = self._summarize_one(image_info,openai_client,vl_model,file_title)
        return summaries
    def _summarize_one(self, image_info:ImageInfo, openai_client:OpenAI, vl_model:str, file_title:str) -> str:
        try:
            image_context = image_info.context.titel + "\n" + image_info.context.pre_text+"\n"+image_info.context.post_text

            with open(image_info.path,"rb") as f:
                base64_image = base64.b64encode(f.read()).decode("utf-8") #将读取的图片转为base64编码 这一步是让文件转为ai能读懂的状态
                response = openai_client.chat.completions.create(
                    model=vl_model,
                    messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",  # 告诉 API：这是一段文字
                                "text": (
                                    f"任务：为Markdown文档中的图片生成一个简短的中文标题。\n"
                                    f"背景信息：\n"
                                    f"  1. 所属文档标题：\"{file_title}\"\n"
                                    f"  2. 图片上下文：{image_context}\n"
                                    f"请结合图片内容和上述上下文信息，"
                                    f"用中文简要总结这张图片的内容，"
                                    f"生成一个精准的中文标题（不要包含图片二字）。"
                                ),
                            },
                            {
                                "type": "image_url",  # 告诉 API：这是一张图片
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=100
                )

                summary = response.choices[0].message.content
                return summary
        except Exception as e:
            self.logger.warning(f"调用VLM生成摘要失败，图片名称：{image_info.name} - 原因: {str(e)}")
            return "图片描述"

    def _enforce_rate_limit(self,request_timestamps:deque[float],
                            requests_per_minute:int,window:int = 10):
        """
        这个函数的作用是为了实现滑动窗口的限制模型调用次数
        位置在上方的for循环中 说明了它主要的是通过time.sleep进行的限制
        关于request是队列 需要注意的是队列不能再循环中进行删除
        """
        now = time.time()

        # 主要的实现原理是通过记录api调用时的时间 然后减去window 来计算需要等待的时间
        # 用队列来约束个数 以及自然的过期时间
        # 1.首先清理过期的队列
        while request_timestamps and now - request_timestamps[0] >= window:
            request_timestamps.popleft()
        # 2.根据队列长度进行判断
        if len(request_timestamps) < requests_per_minute:
            request_timestamps.append(time.time())
        elif len(request_timestamps) == requests_per_minute:
            wait_time = window - (time.time() - request_timestamps[0])

            if wait_time > 0:
                self.logger.warning(f"限流,等待时间:{wait_time}")
                time.sleep(wait_time)
            now = time.time()

            while request_timestamps and now - request_timestamps[0]>=window:
                request_timestamps.popleft()
                
            request_timestamps.append(time.time())

class ImageUploader:
    def __init__(self,logger:str,name:str):
        self.logger = logger
        self.name = name
    def upload_and_replace(self, md_content: str, image_info_list: list[ImageInfo], summaries: dict[str, str],
                            file_title: str, minio_bucket: str, minio_endpoint: str) -> str:        
        """
        本节点的目的:
        0.本届点的一切异常检测
        1.将摘要写入新的md文件
        2.将图片存入minio库中
        3.将新的minio链接+摘要一起写入新的md文件
        传入的值以及对应作用:
        md_content: md文档中的整个上下文
        image_info_list: 所有的图片对象的详细文件
        summeries: 摘要
        md_path_obj.stem: md对象的文件名 用于存储到桶中
        """
        md_content_new:str = ""
        # 任务1 图片的上传 minio
        remote_urls:dict[str,str] = self._upload_all(image_info_list,file_title,minio_bucket,minio_endpoint)

        # 任务2 图片的摘要以及路径替换
        md_content_new = self._replace_in_md(md_content, summaries, remote_urls)

        return md_content_new
    
    def _upload_all(self,image_info_list,file_title,minio_bucket,minio_endpoint):
        """
        预期最终生成结果
        return:
                remote_urls = {
                    '01ff135dc95789f7cb428c34df92a77869db4f4e70b83d663d1c485a17e416c1.jpg': 'http://192.168.6.160:9000/bucket/01ff135dc95789f7cb428c34df92a77869db4f4e70b83d663d1c485a17e416c1.jpg',
                    '10d2f007e02047a07d46e75a81db7f96811916c0f5ff662fa23ce215dadcbbe1.jpg': 'http://192.168.6.160:9000/bucket/10d2f007e02047a07d46e75a81db7f96811916c0f5ff662fa23ce215dadcbbe1.jpg'
                }
        """
        remote_urls = {}
        try:
            minio_client = StorageClients.get_minio_client()
        except Exception as e:
            self.logger.error(f"获取客户端失败{e}")
            # 使用全局降级策略 将图片的链接返回为本地的相对路径
            for image_info in image_info_list:
                remote_urls[image_info.name] = image_info.path
        
        for image_info in image_info_list:
            try:
                file_object = f"{file_title}/{image_info.name}" #定义文件存放的路径
                minio_client.fput_object(minio_bucket,file_object,image_info.path) #将文件进行上传
                remote_urls[image_info.name] = f"{minio_endpoint}/{minio_bucket}/{file_object}"
            except Exception as e:
                self.logger.warning(f"上传图片失败{image_info.name}失败{e}")
                remote_urls[image_info.name] = image_info.path
        return remote_urls

    def _replace_in_md(self,md_content:str,summaries:dict,remote_urls):
        """
        本节点的目标是为了实现将文档中的图片摘要以及路径进行替换为上面的返回值
        思路进行正则表达式进行匹配替换
        输入:
        md_content md文档中的内容
        remote_urls:dict[str,str] remote_urls
        summaries:dict[str,str] summary
        return:
        md_content_new : str
        """
        pattern = re.compile(r"!\[(.*?)\]\((.*?)\)") 
        # 这个正则表达式使用了匹配组的方式 () () 括号中能够将匹配的字符进行拷贝 调用时使用group(1) 或者/1 /2
        def replace(match):
            origin_image_path = match.group(2)
            origin_image_name = Path(origin_image_path).name #获取到当前图片的名称 为后续匹配做准备
            for image_name,image_summary in summaries.items():
                if origin_image_name == image_name: # 如果匹配成功的话进行替换
                    self.logger.info(f"{image_name}匹配成功")
                    final_ans = f"![{image_summary}]({remote_urls[image_name]})"
                    return final_ans
            return match.group(0)
        return pattern.sub(replace,md_content)


class MdImgNode(BaseNode):
    """Md中的处理节点"""

    name:str = "md_img_node"

    def __init__(self):
        super().__init__() #继承父类中init的方法 当子类对init进行重写时 需要自己重写调用
        self.md_file_headler = MdFileHandler(self.logger,self.name)
        self.image_scanner = ImageScanner(self.logger,self.name)
        self.vlm_summarizer = VLMSummarizer(self.logger,self.name)
        self.image_uploader = ImageUploader(self.logger,self.name)

    def process(self, state:ImportGraphState) -> ImportGraphState|dict:
        """
        目标: 将md文档中的图片进行填写摘要 
        输入:将上个文件解析处的md文档路径
        输出:一个新的md文档 其中对于摘要进行修改
        """
        config = self.config
        md_content,md_path_obj,image_path_obj = self.md_file_headler.read_md(state)

        if not image_path_obj.exists(): #当图片对应文件夹不存在时证明没有图片
            self.logger.info(f"{md_path_obj} 没有引用任何图片,无需执行后续业务流程")
            state['md_content'] = md_content
            return state
        # 第二个子类开始处理任务
        image_info_list: list[ImageInfo] = self.image_scanner.scan_img_dir(
            md_content,
            image_path_obj,
            config.image_extensions,
            config.img_content_length
        )
        summeries:dict[str,str] = self.vlm_summarizer.summarize_all(image_info_list,
                                                                    md_path_obj.stem,config.vl_model,
                                                                    config.requests_per_minute)
        md_content_new = self.image_uploader.upload_and_replace(
            md_content,image_info_list,summeries,md_path_obj.stem,
            config.minio_bucket,config.get_minio_base_url()
        )
        self.md_file_headler.backup(md_path_obj,md_content_new)
        state['md_content'] = md_content_new
        return state

# if __name__ == "__main__":
#     setup_logging()E:\atguigu_project\output\9bab4fa0-5823-402e-99c8-63f93636a875\hak180产品安全手册\auto\hak180产品安全手册.md
#     state = {
#         "md_path": r""
#     }
#     node = MdImgNode()
#     final_state = node(state)
#     print(json.dumps(final_state, ensure_ascii=False, indent=4))