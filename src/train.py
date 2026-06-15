import time
from itertools import chain

import torch
from torch.utils.tensorboard import SummaryWriter
from model import TranslationModel
from dataset import get_dataloader
import config
from src.config import LEARNING_RATE
from tokenizer import ChineseTokenizer, EnglishTokenizer
from tqdm import tqdm


def train_one_epoch(dataloader, model, loss_function, optimizer, device):
    """
    训练一个 epoch。

    :param dataloader: 数据加载器。
    :param model: 训练模型
    :param loss_function: 损失函数。
    :param optimizer: 优化器。
    :param device: 设备。
    :return: 平均损失。
    """
    model.train()
    total_loss = 0
    for inputs, targets in tqdm(dataloader,'训练'):
        inputs, targets = inputs.to(device), targets.to(device)
        # inputs.shape: [batch_size, seq_len]
        # targets.shape: [batch_size, seq_len]

        # 梯度清零
        optimizer.zero_grad()

        # 源系列pad mask
        src_pad_mask = (inputs == model.src_embedding.padding_idx)
        # 解码器输入
        decoder_input = targets[:, :-1]
        # decoder_input.shape: [batch_size, tgt_len - 1]
        # 目标序列pad mask
        tgt_pad_mask = (decoder_input == model.tgt_embedding.padding_idx)
        # tgt_mask 生成
        tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_input.shape[1]).to(device)



        decoder_outputs = model(inputs, src_pad_mask, decoder_input, tgt_mask, tgt_pad_mask)
        # decoder_outputs.shape: [batch_size, tgt_len - 1, en_vocab_size]

        decoder_targets = targets[:, 1:]
        # decoder_targets.shape: [batch_size, tgt_len - 1]

        # 计算损失
        loss = loss_function(decoder_outputs.reshape(-1, decoder_outputs.shape[-1]),
                             decoder_targets.reshape(-1))

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def train():
    """
    模型训练
    :return:
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader = get_dataloader(train=True)
    # 构建tokenizer词表
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR/'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR/'en_vocab.txt')
    # 构建模型
    model = TranslationModel(zh_vocab_size=zh_tokenizer.vocab_size,
                             en_vocab_size=en_tokenizer.vocab_size,
                             zh_padding_index=zh_tokenizer.pad_token_id,
                             en_padding_index=en_tokenizer.pad_token_id).to(device)

    # 损失函数
    loss_function = torch.nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # TensorBoard 的日志写入
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))

    best_loss = float('inf')
    for epoch in range(1, config.EPOCHS + 1):
        print(f"EPOCH:{epoch}".center(30,'='))
        avg_loss = train_one_epoch(dataloader, model, loss_function, optimizer, device)
        print(f"loss:{avg_loss}")
        writer.add_scalar('loss', avg_loss, epoch)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), config.MODELS_DIR / 'model.pt')
            print("模型已保存")
        else:
            print("损失值不是最优，模型不进行保存")



if __name__ == "__main__":
    train()