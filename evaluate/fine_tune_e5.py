import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

#环境配置
os.environ["WANDB_DISABLED"] = "true"  # 禁用wandb日志
torch.manual_seed(42) 

#1: 加载JSONL数据
data_file = "/Users/wangyining/Desktop/kcl/individuals/individual_project/data/fine_tune_data.jsonl"  
with open(data_file, "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

#2: 构建Dataset对象
dataset = Dataset.from_list([{
    "text1": pair["text_pair"][0],
    "text2": pair["text_pair"][1],
    "label": float(pair["label"])
} for pair in data])
dataset = dataset.train_test_split(test_size=0.1)

#3: 加载模型与分词器
model_name = "intfloat/e5-large-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=1,
    problem_type="regression"
)

#4: 数据预处理
def preprocess(example):
    return tokenizer(
        example["text1"],
        example["text2"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

encoded_dataset = dataset.map(preprocess, batched=True)

#设置label映射函数
def add_label(example):
    example["labels"] = torch.tensor(example["label"], dtype=torch.float32)
    return example

encoded_dataset.set_transform(add_label)

#5: 训练参数配置
training_args = TrainingArguments(
    output_dir="./finetuned_e5",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="./logs",
    report_to="none",
    save_total_limit=1,
    save_strategy="epoch",
)

#6: 开始训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"],
)

print("Training begins...")
trainer.train()

#保存模型
save_dir = "./finetuned_e5"
os.makedirs(save_dir, exist_ok=True)

trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"Training completed! Model and tokenizer saved in {save_dir}")