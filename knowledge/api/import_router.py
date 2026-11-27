from atexit import register
import os

from click import File
from fastapi import BackgroundTasks, Depends, FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from fastapi import FastAPI, Request, BackgroundTasks, Depends, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from knowledge.core.deps import get_import_file_service
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.upload_schema import TaskStatusResponse, UploadResponse
from knowledge.services.file_import_service import ImportFileService
from knowledge.utils.task_util import get_task_info


def register_router(app:FastAPI):

    @app.get("/import")
    async def import_root():
        return FileResponse(path=os.path.join(get_front_page_dir(),"import.html"))

    @app.post("/upload",response_model=UploadResponse)
    # response_model 用于对返回值进行约束
    async def upload_file_endpoint(
        backgroup_tasks:BackgroundTasks,
        file:UploadFile = File(...),
        service:ImportFileService = Depends(get_import_file_service)
        # Depends依赖注入 在调用该节点之前进行获取该节点
        # 主要作用是能够省去在函数内部调用别的方法进行获取
    ):
        task_id,file_dir,import_file_path = service.process_upload_file(file)
        backgroup_tasks.add_task(service.run_import_graph,task_id,file_dir,import_file_path)
        # 立刻返回task_id 然后开始轮询

        return UploadResponse(message = "文件上传成功",task_id = task_id)

    @app.get("/status/{task_id}",response_model=TaskStatusResponse)
    async def get_status_endpoint(task_id:str):
        task_info = get_task_info(task_id)
        return TaskStatusResponse(**task_info)


def create_app() -> FastAPI:
    app = FastAPI(description="知识库导入",version='v1.0')

    app.add_middleware(
        CORSMiddleware,
        allow_origins = ["*"],
        allow_credentials = True,
        allow_methods = ["*"],
        allow_headers=["*"]
    )
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        import traceback
        return JSONResponse(
            status_code=500,
            content={
                "error": str(exc),
                "traceback": traceback.format_exc()
            }
        )

    front_page_dir = get_front_page_dir()
    # 用于获取前端资源的路径 并且将资源进行挂载 
    # 这里挂载的意思分为静态挂载和挂载api
    # app.mount("/front",挂载文件) 
    # 意味着在/front下的api都可以获取对应文件下的文件
    # from user_service import app as user_app 
    # app.mount("/front",user_app)
    # 这样实现了 在/front 处理对应的api时比如/front/test 
    # 会被转发到user_app中去寻找/test这个路径
    if front_page_dir and os.path.exists(front_page_dir):
        app.mount("/front",StaticFiles(directory=front_page_dir))

    register_router(app)
    return app

if __name__ == '__main__':
    uvicorn.run(app=create_app(),host="0.0.0.0",port=8000,log_level="info")
