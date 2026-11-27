"""
                                  +-----------+                        
                                  | __start__ |                        
                                  +-----------+                        
                                         *                             
                                         *                             
                                         *                             
                                  +------------+                       
                                  | entry_node |.                      
                            ......+------------+ .....                 
                       .....           .              .....            
                 ......                .                   ....        
              ...                     .                        .....   
+----------------+                   ..                             ...
| pdf_to_md_node |                 ..                                 .
+----------------+               ..                                   .
               ***            ...                                     .
                  **        ..                                        .
                    **    ..                                          .
                +-------------+                                       .
                | md_img_node |                                       .
                +-------------+                                       .
                        *                                             .
                        *                                             .
                        *                                             .
            +---------------------+                                   .
            | document_split_node |                                   .
            +---------------------+                                   .
                        *                                             .
                        *                                             .
                        *                                             .
        +----------------------------+                                .
        | item_name_recognition_node |                                .
        +----------------------------+                                .
                        *                                             .
                        *                                             .
                        *                                             .
            +--------------------+                                    .
            | bge_embedding_node |                                    .
            +--------------------+                                    .
                        *                                             .
                        *                                             .
                        *                                             .
            +--------------------+                                  ...
            | import_milvus_node |                             .....   
            +--------------------+                         ....        
                               ***                    .....            
                                  ***            .....                 
                                     **       ...                      
                                    +---------+                        
                                    | __end__ |                        
                                    +---------+         
"""
import json
from ssl import create_default_context

from langgraph.graph import END, StateGraph

from knowledge.processor.import_process.base import setup_logging
from knowledge.processor.import_process.nodes.bge_embedding import BgeEmbeddingChunksNode
from knowledge.processor.import_process.nodes.document_split import DocumentSplitNode
from knowledge.processor.import_process.nodes.entry import EntryNode
from knowledge.processor.import_process.nodes.import_milvus import ImportMilvusNode
from knowledge.processor.import_process.nodes.item_name_recognition import ItemNameRecognitionNode
from knowledge.processor.import_process.nodes.md_img import MdImgNode
from knowledge.processor.import_process.nodes.pdf_to_md import PdfToMdNode
from knowledge.processor.import_process.state import ImportGraphState, create_default_state

def router(state:ImportGraphState)->str:
    if state.get("is_md_read_enabled"):
        return "md_img_node"
    elif state.get("is_pdf_read_enabled"):
        return "pdf_to_md_node"
    return "END"


def create_import_graph():

    graph = StateGraph(ImportGraphState)

    nodes = {
        "entry_node":EntryNode(),
        "pdf_to_md_node":PdfToMdNode(),
        "md_img_node":MdImgNode(),
        "document_split_node":DocumentSplitNode(),
        "item_name_recognition_node":ItemNameRecognitionNode(),
        "bge_embedding_node":BgeEmbeddingChunksNode(),
        "import_milvus_node":ImportMilvusNode()
    }

    graph.set_entry_point("entry_node")

    for node_name,node_obj in nodes.items():
        graph.add_node(node_name,node_obj)

    graph.add_conditional_edges("entry_node",router,{
        "pdf_to_md_node" : "pdf_to_md_node",
        "md_img_node":"md_img_node",
        "END":END
    })
    graph.add_edge("pdf_to_md_node","md_img_node")
    graph.add_edge("md_img_node","document_split_node")
    graph.add_edge("document_split_node","item_name_recognition_node")
    graph.add_edge("item_name_recognition_node","bge_embedding_node")
    graph.add_edge("bge_embedding_node","import_milvus_node")

    graph_complie = graph.compile()

    return graph_complie

kb_import_graph = create_import_graph()

if __name__ == "__main__":
    setup_logging()
    state = create_default_state(
        import_file_path=r"E:\atguigu_project\shopkeeper_brain\doc\华为显示器 B3-211H 用户指南-(NSN-21BZ,02,zh-cn).pdf",
        file_dir="E:/atguigu_project/temp_dir"
    )
    final_state = None
    for event in kb_import_graph.stream(state):
        for node_name,state in event.items():
            print(f"节点名称:{node_name}")
            final_state = state

    print("整个文件已经全部处理成功")