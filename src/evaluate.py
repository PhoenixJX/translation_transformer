import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

from src import config
from src.dataset import get_dataloader
from src.predict import predict_batch
from tokenizer import ChineseTokenizer, EnglishTokenizer
from model import TranslationModel


def evaluate(dataloader, model, zh_tokenizer, en_tokenizer, device):
    references = [] # [[[3,4,43,123],[14,33,424,12,44]]]
    predictions = [] # [[24,55,2],[123,44,322,5,22]]

    special_tokens = [en_tokenizer.sos_token_id, en_tokenizer.eos_token_id, en_tokenizer.pad_token_id]

    for inputs, targets in tqdm(dataloader,'评估'):
        inputs = inputs.to(device)
        # inputs.shape: [batch_size, seq_len]

        targets = targets.tolist()
        # 参考译文：targets.shape: [batch_size, seq_len]

        batch_result = predict_batch(inputs, model, zh_tokenizer, en_tokenizer, device)
        # 预测译文：[[4,6,7],[11,24,55,77],[25,44,154]...]

        # 处理预测结果
        predictions.extend(batch_result)

        # 获取参考译文
        references.extend([[[index for index in target if index not in special_tokens]] for target in targets])
    return corpus_bleu(references, predictions)

def run_evaluate():
    # 准备资源
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # tokenizer
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    # 模型
    model = TranslationModel(zh_vocab_size=zh_tokenizer.vocab_size,
                             en_vocab_size=en_tokenizer.vocab_size,
                             zh_padding_index=zh_tokenizer.pad_token_id,
                             en_padding_index=en_tokenizer.pad_token_id).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))

    # 加载数据集
    dataloader = get_dataloader(train=False)

    bleu = evaluate(dataloader, model, zh_tokenizer, en_tokenizer, device)
    print(f'bleu: {bleu}')


if __name__ == '__main__':
    run_evaluate()