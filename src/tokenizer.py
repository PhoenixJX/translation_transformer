from abc import abstractmethod
from nltk import word_tokenize, TreebankWordDetokenizer
from tqdm import tqdm
import config

class BaseTokenizer:
    unk_token = '<unk>'
    pad_token = '<pad>'
    sos_token = '<sos>'
    eos_token = '<eos>'

    def __init__(self, vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(self.vocab_list)

        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        self.index2word = {index: word for index, word in enumerate(vocab_list)}

        self.unk_token_id = self.word2index[self.unk_token]
        self.pad_token_id = self.word2index[self.pad_token]
        self.sos_token_id = self.word2index[self.sos_token]
        self.eos_token_id = self.word2index[self.eos_token]

    @staticmethod
    @abstractmethod
    def tokenize(text):
        pass

    @classmethod
    def from_vocab(cls, vocab_file):
        # 1. 加载词表文件
        with open(vocab_file, 'r', encoding='utf-8') as f:
            vocab_list = [line.rstrip('\n') for line in f]
        return cls(vocab_list)

    @classmethod
    def build_vocab(cls, sentences, vocab_file):
        # 构建词表(训练集)
        vocab_set = set()
        for sentence in tqdm(sentences, desc='构建词表'):
            for word in cls.tokenize(sentence):
                if word.strip() != '':
                    vocab_set.add(word)
        vocab_list = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + list(vocab_set)
        print(f"词表大小：{len(vocab_list)}")

        # 保存词表
        with open(vocab_file, 'w', encoding='utf-8') as f:
            for word in vocab_list:
                f.write(word + '\n')
        print("词表保存完毕")

    def encode(self, text, seq_len, add_sos_eos=False):
        """
        编码句子为索引。

        :param sentence: 输入句子。
        :param seq_len: 序列长度。
        :param add_sos_eos: 是否加起始结束符。
        :return: 索引列表。
        """
        tokens = self.tokenize(text)
        indexes = [self.word2index.get(token, self.unk_token_id) for token in tokens]

        if add_sos_eos:
            indexes = indexes[:seq_len - 2]
            indexes = [self.sos_token_id] + indexes + [self.eos_token_id]
        else:
            indexes = indexes[:seq_len]

        if len(indexes) < seq_len:
            indexes += [self.pad_token_id] * (seq_len - len(indexes))

        return indexes

    @abstractmethod
    def decode(self,word_ids):
        pass

class ChineseTokenizer(BaseTokenizer):
    @staticmethod
    def tokenize(text):
        return list(text)

    def decode(self, word_ids):
        word_list = [self.index2word[word_id] for word_id in word_ids]
        return ''.join(word_list)

class EnglishTokenizer(BaseTokenizer):
    @staticmethod
    def tokenize(text):
        return word_tokenize(text)

    def decode(self, word_ids):
        word_list = [self.index2word[word_id] for word_id in word_ids]
        return TreebankWordDetokenizer().detokenize(word_list)

if __name__ == "__main__":
    print(ChineseTokenizer.tokenize("我喜欢乘坐地铁。"))
    print(EnglishTokenizer.tokenize("I'm happy."))