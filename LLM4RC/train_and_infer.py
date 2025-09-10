# train_and_infer.py

import os

os.environ['RECBLE_DISABLE_DISTRIBUTED'] = '1'  # 防止 distributed barrier

import warnings

warnings.filterwarnings('ignore', category=FutureWarning)  # 忽略 pandas 警告

import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.general_recommender import LightGCN
from recbole.trainer import Trainer
import pandas as pd


def run_lightgcn_inference():
    config = Config(
        model='LightGCN',
        dataset='ml-1m',
    )

    # 后期赋值
    config['eval_setting'] = 'TO_RS,full'
    config['topk'] = [10]
    config['valid_metric'] = 'Recall@10'
    config['neg_sampling'] = None
    config['epochs'] = 10
    config['train_batch_size'] = 2048

    # ✅ 关键修复：使用 torch.device 而不是字符串
    config['device'] = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 创建数据集
    dataset = create_dataset(config)
    print(f"📊 数据集加载完成：用户数={dataset.user_num}, 物品数={dataset.item_num}")

    # 数据准备
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # 初始化模型
    model = LightGCN(config, train_data.dataset).to(config['device'])

    # 训练
    trainer = Trainer(config, model)
    trainer.fit(train_data, valid_data)

    # 推理
    model.eval()
    rec_items = {}
    user_list = dataset.uid_list[:50]  # 前 50 个用户

    with torch.no_grad():
        for user_id in user_list:
            uid = int(user_id)
            interaction = torch.tensor([[uid]]).to(config['device'])
            scores = model.full_sort_predict(interaction)
            _, topk_idxs = torch.topk(scores, 10)
            item_tokens = [dataset.iid2token[iid.item()] for iid in topk_idxs]
            rec_items[uid] = item_tokens

    # 保存结果
    df = pd.DataFrame(list(rec_items.items()), columns=['user_id', 'rec_items'])
    df.to_csv('lightgcn_top10_recommendations.csv', index=False)
    print("✅ 推荐结果已保存到 lightgcn_top10_recommendations.csv")
    return df


if __name__ == "__main__":
    run_lightgcn_inference()