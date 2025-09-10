from recbole.quick_start import run_recbole
from recbole.data import create_dataset, data_preparation
from recbole.config import Config
from recbole.model.general_recommender import BPR, LightGCN
from recbole.data.interaction import Interaction
import torch
import pandas as pd

def run_lightgcn_inference():
    # 配置
    config = Config(
        model='LightGCN',
        dataset='ml-1m',
        config_file_list=['recbole/properties/overall.yaml'],
        config_dict={
            'gpu_id': 0,
            'use_gpu': True,
            'eval_setting': 'TO_RS,full',
            'topk': [10],
            'valid_metric': 'Recall@10',
            'neg_sampling': None,
        }
    )

    # 创建数据集
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # 加载预训练模型（或训练）
    model = LightGCN(config, train_data.dataset).to(config['device'])
    # 如果没有预训练权重，先训练
    from recbole.trainer import Trainer
    trainer = Trainer(config, model)
    trainer.fit(train_data, valid_data)

    # 推理：为每个用户生成 Top-10 推荐
    model.eval()
    rec_items = {}
    user_list = list(dataset.uid2token.keys())[1:100]  # 取前 100 个用户做实验

    with torch.no_grad():
        for user_id in user_list:
            uid = int(user_id)
            interaction = Interaction({'user_id': torch.tensor([uid])})
            scores = model.full_sort_predict(interaction)
            topk_scores, topk_idxs = torch.topk(scores, 10)
            item_ids = [dataset.iid2token[iid] for iid in topk_idxs.cpu().numpy()]
            rec_items[user_id] = item_ids

    # 保存推荐结果
    df = pd.DataFrame(list(rec_items.items()), columns=['user_id', 'rec_items'])
    df.to_csv('lightgcn_top10_recommendations.csv', index=False)
    print("✅ 推荐结果已保存到 lightgcn_top10_recommendations.csv")
    return df

if __name__ == "__main__":
    run_lightgcn_inference()