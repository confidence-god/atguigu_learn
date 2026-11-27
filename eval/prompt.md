## 生成评估测试集
[核心目的]
    生成一份用于ragas评估的评估测试集
[已知背景]
1.待提取问题的文档为: eval\hak180产品安全手册_new.md
[具体要求]
1.生成的评估测试集为qa.csv 保存在eval目录下
2.格式使用csv格式,编码集为utf-8 bom
3.文件包含两列:question,ground_truth
4.生成10对问答
5.每一个问题要用:"hak180烫金机:"作为问题的前缀

#### 个人理解 ragas主要是通过模型通过该文档的测试集合
#### 包括模型生成的问题和参考答案 用于和生成后的答案以及参考上下文对比
## 生成评估测试程序 
[核心目的]
    生成一份基于ragas的评估测试程序
[已知背景]
1.已经准备好了评估测试集 eval\qa.csv
2.rag的程序入口在knowledge\processor\query_process\main_graph.py
3.上下文要从state中的reranked_docs提取
4.评估过程需要使用到embedding和llm模型客户端请使用
  knowledge\utils\embedding_util.py
  knowledge\utils\client\ai_clients.py
[具体要求]
1.评估程序要产生五个指标:Faistfulness,Answer Relevancy,
Context Preciseion,Context Recall,Answer Correctness
2.请你将评估的结果写入eval文件夹下,包括九列
question,contexts,answer,ground_truth,Faithfulness,Answer,
Relevancy,Context Precision,Context Recall,Answer Correctness
(上面列名如果有错误请你帮我修正) 
3.程序需要每一个函数都使用中文注释
4.所有核心步骤的函数,都要使用step_1_xx,step_2_xx作为函数前缀
5.评估程序名称为eval.py 保存在eval目录下