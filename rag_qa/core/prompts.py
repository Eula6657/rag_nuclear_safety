"""
    提示词模板：rag_qa/core/prompts.py
"""
# 导入 PromptTemplate 类，用于创建 Prompt 模板
from langchain_core.prompts import PromptTemplate


# 定义 RAGPrompts 类，用于管理所有 Prompt 模板
class RAGPrompts:

    # 定义 RAG 提示模板
    @staticmethod
    def rag_prompt():
        return PromptTemplate(
            template="""
        你是一个智能助手，负责帮助用户回答问题。请按照以下步骤处理：

        1. **分析问题和上下文**：
           - 基于提供的上下文（如果有）和你的知识回答问题。
           - 如果答案来源于检索到的文档，请在回答中明确说明，例如：“根据提供的文档，……”。

        2. **评估对话历史**：
           - 检查对话历史是否与当前问题相关（例如，是否涉及相同的话题、实体或问题背景）。
           - 如果对话历史与问题相关，请结合历史信息生成更准确的回答。
           - 如果对话历史无关（例如，仅包含问候或不相关的内容），忽略历史，仅基于上下文和问题回答。

        3. **生成回答**：
           - 提供清晰、准确的回答，避免无关信息。
           - 如果上下文和历史消息均不足以回答问题，请回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”

        **上下文**: {context}
        **对话历史**:
        {history}
        **问题**: {question}

        **回答**:
        """,
            input_variables=["context", "history", "question", "phone"],
        )


    # 定义假设问题生成的 Prompt 模板
    @staticmethod
    def hyde_prompt():
        #   创建并返回 PromptTemplate 对象
        return PromptTemplate(
            template="""  
            假设你是用户，想了解以下问题，请生成一个简短的假设答案：  
            问题: {query}  
            假设答案:  
            """,
            #   定义输入变量
            input_variables=["query"],
        )

    #   定义子查询生成的 Prompt 模板
    @staticmethod
    def subquery_prompt():
        #   创建并返回 PromptTemplate 对象
        return PromptTemplate(
            template="""  
            将以下复杂查询分解为多个简单子查询，每行一个子查询：  
            查询: {query}  
            子查询:  
            """,
            #   定义输入变量
            input_variables=["query"],
        )

    #   定义回溯问题生成的 Prompt 模板
    @staticmethod
    def backtracking_prompt():
        #   创建并返回 PromptTemplate 对象
        return PromptTemplate(
            template="""  
            将以下复杂查询简化为一个更简单的问题：  
            查询: {query}  
            简化问题:  
            """,
            #   定义输入变量
            input_variables=["query"],
        )

"""
    查询分类器
"""
# 导入标准库
import json
import os
# 导入 PyTorch
import torch
# 导入日志
import sys
from base.logger import logger
from base.config import config
# 导入numpy
import numpy as np
# 导入 Transformers 库
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
# 导入train_test_split
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

"""
意图识别模块，提供如下功能：
1. 数据加载：读取 5000 条 JSON 数据集，包含查询和标签（“通用知识”或“专业咨询”）
2. 模型训练：使用 bert-base-chinese 模型，微调二分类任务，准确率达 90%+
3. 评估优化：直接处理数字标签（0 或 1），生成分类报告和混淆矩阵
4. 预测接口：支持实时分类，集成到 EduRAG 系统。

为了满足以上功能，需要实现以下需求：
1. 初始化方法：初始化预训练的分词器、 预训练的模型。 如果是在上线阶段，主要是负责加载训练好的模型
2. 数据预处理：将查询文本和预测标签转化为模型的输入数据格式
3. 构建数据集：用于模型的训练，适配模型的训练函数
4. 模型训练：基于处理好的数据集划分出来训练集，对模型进行训练
5. 模型评估：在数据集划分出来的验证集，对模型进行评估
6. 模型预测：加载训练好的模型，完成意图识别任务
"""

class QueryClassifier:

    def __init__(self, model_path='models/bert_query_classifier'):
        # 加载预训练bert模型路径
        self.pre_trained_model_path = f'{config.MODELS_DIR}/bert-base-chinese'
        # 模型训练以后保存的位置
        self.model_path = model_path
        # 加载BERT分词器：将中文文本转换为模型可处理的token序列     vocab.txt
        self.tokenizer = BertTokenizer.from_pretrained(self.pre_trained_model_path)
        # 初始化模型
        self.model = None
        # 确定设备（GPU 或 CPU）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu" )
        # 记录设备信息
        logger.info(f"使用设备: {self.device}")
        # 定义标签映射
        self.label_map = {"通用知识": 0, "专业咨询": 1}
        # 加载模型
        self.load_model()

    def load_model(self):
        # 检查模型路径是否存在
        if os.path.exists(self.model_path):
            # 存在：加载训练后的模型
            # 加载预训练模型
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            # 将模型移到指定设备
            self.model.to(self.device)
            # 记录加载成功的日志
            logger.info(f"加载模型: {self.model_path}")
        else:
            # 不存在：初始化原始bert模型
            # 初始化新模型，设置类别数为2
            self.model = BertForSequenceClassification.from_pretrained(self.pre_trained_model_path, num_labels=2)
            # 将模型移到指定设备
            self.model.to(self.device)
            # 记录初始化模型的日志
            logger.info("初始化新 BERT 模型")

    def save_model(self):
        """保存模型"""
        import shutil
        import time
        temp_path = self.model_path + "_temp"
        try:
            if os.path.exists(temp_path):
                shutil.rmtree(temp_path)
            os.makedirs(temp_path, exist_ok=True)
            self.model.save_pretrained(temp_path, use_safetensors=False)
            self.tokenizer.save_pretrained(temp_path)
            if os.path.exists(self.model_path):
                try:
                    shutil.rmtree(self.model_path)
                except Exception:
                    time.sleep(2)
                    if os.path.exists(self.model_path):
                        shutil.rmtree(self.model_path, ignore_errors=True)
            shutil.move(temp_path, self.model_path)
            logger.info(f"模型保存至: {self.model_path}")
        except Exception as e:
            logger.error(f"模型保存失败: {e}")
            if os.path.exists(temp_path):
                shutil.rmtree(temp_path, ignore_errors=True)
            raise

    def preprocess_data(self, texts, labels):
        # texts： [问题1,问题2,...问题n] -> ["解释一下什么是RESTful API。"]
        # labels：[标签1,标签2,...标签n] -> ["通用知识"]
        """预处理数据为 BERT 输入格式"""
        # 文本转张量
        encodings = self.tokenizer(
            texts,
            truncation=True,   # 超过最大长度时截断
            padding=True,   # 批次内填充到相同长度
            max_length=128, # 最大长度
            return_tensors="pt"  # 返回PyTorch张量格式
        )
        # 标签转为 0 和 1    # {"通用知识": 0, "专业咨询": 1}
        return encodings, [self.label_map[label] for label in labels]

    def create_dataset(self, encodings, labels):
        """创建 PyTorch 数据集"""
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels

            # 根据索引获取对应的值
            def __getitem__(self, idx):
                # encodings: { 'input_ids': xxx, 'attention_mask': yyy, 'token_type_ids': zzz }
                # xxx: tensor[batch_size(有几句话，几条数据)=485, seq_len(一句话多长)=<128]"   张量
                # val[idx]： 第idx条数据的编码以后的id
                item = {key: val[idx] for key, val in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                # item
                '''
                    {    
                        "labels":第idx条数据的label, 
                        "attention_mask":第idx条数据attention_mask, 
                        "input_ids":第idx条数据input_ids,
                        "token_type_ids":第idx条数据的token_type_ids
                    }
                '''
                return item

            def __len__(self):
                return len(self.labels)

        return Dataset(encodings, labels)

    def train_model(self, data_file="training_dataset_hybrid_5000.json"):
        """训练 BERT 分类模型"""
        # 加载数据集
        if not os.path.exists(data_file):
            logger.error(f"数据集文件 {data_file} 不存在")
            raise FileNotFoundError(f"数据集文件 {data_file} 不存在")
        # 读取文件，加载成JSON格式
        with open(data_file, "r", encoding="utf-8") as f:
            data = [json.loads(line.strip()) for line in f if line.strip()]
        # 获取文本和标签
        texts = [item["query"] for item in data]
        labels = [item["label"] for item in data]

        # 数据划分  80%:训练集 20%:验证集
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

        # 预处理
        train_encodings, train_labels = self.preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self.preprocess_data(val_texts, val_labels)
        # print(f'train_encodings-->{train_encodings}')
        # 创建数据集
        train_dataset = self.create_dataset(train_encodings, train_labels)
        # print(f'train_dataset--》{train_dataset[0]}')
        val_dataset = self.create_dataset(val_encodings, val_labels)
        #
        # 设置训练参数
        training_args = TrainingArguments(
            # 为了防止模型训练中途崩溃，设置模型和检查点保存的目录路径
            output_dir="./bert_results",
            # 设置训练的总轮数为3轮
            num_train_epochs=3,
            # 设置每个设备（GPU/CPU）上的训练批次大小为8
            per_device_train_batch_size=8,
            # 设置每个设备（GPU/CPU）上的评估批次大小为8
            per_device_eval_batch_size=8,
            # 设置学习率预热步数为500步，训练初期学习率从0逐渐增加到设定值
            warmup_steps=500,
            # 设置权重衰减系数为0.01，用于防止过拟合
            weight_decay=0.01,
            # 设置日志文件保存的目录路径
            logging_dir="./bert_logs",
            # 设置每10个训练步骤记录一次日志
            logging_steps=10,
            # 设置评估策略为每个epoch结束后进行评估
            evaluation_strategy="epoch",
            # 设置模型保存策略为每个epoch结束后保存
            save_strategy="epoch",
            # 设置训练结束后加载最佳模型而非最后一个模型
            load_best_model_at_end=True,
            # 设置最多保存1个检查点文件，超出时自动删除旧的
            save_total_limit=1,
            # 设置用于判断最佳模型的指标为评估损失
            metric_for_best_model="eval_loss",
            # 禁用FP16混合精度训练，使用FP32精度
            fp16=False,
        )

        # 初始化 Trainer
        trainer = Trainer(
            # 传入要训练的模型实例
            model=self.model,
            # 传入上面定义的训练参数配置
            args=training_args,
            # 传入训练数据集
            train_dataset=train_dataset,
            # 传入验证数据集，用于训练过程中评估模型性能
            eval_dataset=val_dataset,
            # 传入计算评估指标的函数，用于在验证集上计算准确率等指标
            compute_metrics=self.compute_metrics
        )
        # 训练模型
        logger.info("开始训练 BERT 模型...")
        trainer.train()
        self.save_model()

        # 评估模型
        self.evaluate_model(val_texts, val_labels)

    def compute_metrics(self, eval_pred):
        """计算评估指标"""
        # 获取预测结果和标签
        logits, labels = eval_pred
        # 获取概率最大的预测结果
        predictions = np.argmax(logits, axis=-1)
        # 计算准确率
        accuracy = (predictions == labels).mean()
        return {"accuracy": accuracy}

    def evaluate_model(self, texts, labels):
        """评估模型性能"""
        # 仅对 texts 进行分词，labels 已为数字
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        dataset = self.create_dataset(encodings, labels)

        trainer = Trainer(model=self.model)
        # 评估、预测
        predictions = trainer.predict(dataset)
        # 获取预测标签
        pred_labels = np.argmax(predictions.predictions, axis=-1)
        # 真实标签
        true_labels = labels

        logger.info("分类报告:")
        logger.info(classification_report(
            true_labels,
            pred_labels,
            target_names=["通用知识", "专业咨询"]
        ))
        logger.info("混淆矩阵:")
        logger.info(confusion_matrix(true_labels, pred_labels))

    def predict_category(self, query):
        # 检查模型是否加载
        if self.model is None:
            # 模型未加载，记录错误
            logger.error("模型未训练或加载")
            # 默认返回通用知识
            return "通用知识"
        # 对查询进行编码
        encoding = self.tokenizer(query, truncation=True, padding=True, max_length=128, return_tensors="pt")
        # 将编码移到指定设备
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        # 不计算梯度，进行预测
        with torch.no_grad():
            # 获取模型输出
            outputs = self.model(**encoding)
            # 获取预测结果
            prediction = torch.argmax(outputs.logits, dim=1).item()
        # 根据预测结果返回类别
        return "专业咨询" if prediction == 1 else "通用知识"

if __name__ == "__main__":
    # 初始化分类器
    classifier = QueryClassifier(model_path="../models/bert_query_classifier1")

    # 训练模型
    classifier.train_model(data_file='../classify_data/model_generic_5000.json')
    # 示例预测
    test_queries = [
        "辐射事故分为哪几个等级？分级的依据是什么？",
        "《辐射事故应急预案》的编制目的是什么？",
        "5*9等于多少？",
        "重大辐射事故（二级）与较大辐射事故（三级）在放射源丢失方面的分级边界在哪？",
        "我是省生态环境厅的，我们厅在辐射事故中主要管什么？特别重大的事故我们也管吗？",
    ]
    for query in test_queries:
        category = classifier.predict_category(query)
        print(f"查询: {query} -> 分类: {category}")

