import copy
import os.path
import string
import nltk
import numpy as np

# 设置nltk数据路径为本地文件夹
nltk.data.path.append('./nltk_data')

#  加载停用词
stopwords = set(nltk.corpus.stopwords.words('english'))
#  文本类别
text_type = {'World': 0, 'Sci/Tech': 1, 'Sports': 2, 'Business': 3}


def load(path, type_r, show_progress=True):
    """
    加载数据并进行预处理
    :param path: 数据路径
    :param type_r: 使用的单词还原方法 (stemmer/lemmatizer)
    :param show_progress: 是否显示处理进度
    :return: 预处理后的文本列表和标签列表
    """
    # 检查文件是否存在
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件不存在: {path}")
    
    x, y = [], []
    trans = str.maketrans('', '', string.punctuation)
    
    # 初始化词干提取器或词形还原器
    if type_r == 'stemmer':
        stemmer = nltk.stem.porter.PorterStemmer()
        re_func = stemmer.stem
    elif type_r == 'lemmatizer':
        lemmatizer = nltk.stem.WordNetLemmatizer()
        re_func = lemmatizer.lemmatize
    else:
        raise ValueError(f'不支持的单词还原方法: {type_r}. 请使用 "stemmer" 或 "lemmatizer"')
    
    # 使用with语句确保文件正确关闭
    with open(path, 'r', encoding='utf-8') as file:
        # 计算总行数以显示进度
        lines = file.readlines()
        total_lines = len(lines)
        
        for i, line in enumerate(lines):
            try:
                temp = line.split('|')  # 将类别和文本分离开
                if len(temp) < 2:
                    print(f"警告: 第{i+1}行格式错误，跳过该行")
                    continue
                    
                # 预处理文本
                sent = temp[1].strip().lower()  # 全小写
                sent = sent.translate(trans)  # 去除标点符号
                
                # 使用空格分词
                words = sent.split()  # 将文本按空格标记化
                
                # 优化：合并去停用词、去数字和词形还原步骤，减少循环次数
                processed_words = []
                for word in words:
                    if word not in stopwords and not word.isdigit():
                        processed_words.append(re_func(word))
                
                x.append(processed_words)
                
                # 预处理类别
                category = temp[0].strip()
                if category in text_type:
                    y.append(text_type[category])
                else:
                    print(f"警告: 第{i+1}行包含未知类别 '{category}'，跳过该行")
                    x.pop()  # 移除对应的文本
            except Exception as e:
                print(f"处理第{i+1}行时出错: {str(e)}，跳过该行")
                
            # 显示进度
            if show_progress and (i+1) % 100 == 0:
                print(f"已处理 {i+1}/{total_lines} 行")
    
    print(f"数据加载完成: 共处理 {len(x)} 条有效数据")
    return x, y


def words2dic(sent):
    """
    生成数据对应的文本库id
    :param sent: 数据集
    :return: 文本库
    """
    dicts = {}
    i = 0
    for words in sent:
        for word in words:
            if word not in dicts:
                dicts[word] = i
                i += 1
    return dicts


def train_TF(data_x, data_y):
    """
    朴素贝叶斯训练
    :param data_x:训练数据
    :param data_y:真值
    """
    # 构建词典，用于生成统计矩阵
    dicts = words2dic(data_x)
    # n(w_i in w_c) 创建词频矩阵
    word_fre = np.zeros((len(dicts), 4), dtype=np.int32)
    # n(c, text) 每类下的句总数
    sent_fre = np.zeros((1, 4), dtype=np.int32)
    # 更新矩阵
    for x, y in zip(data_x, data_y):
        for word in x:
            word_fre[dicts[word], y] += 1
        sent_fre[0, y] += 1
    # 计算P(c) - 先验概率
    total_docs = len(data_y)
    p_c = sent_fre / total_docs
    
    # 计算P(w_i|c)，并加入拉普拉斯平滑
    # 拉普拉斯平滑参数alpha=1
    alpha = 1
    # 计算每类的总词数
    total_words_per_class = np.sum(word_fre, axis=0) + alpha * len(dicts)
    # 应用拉普拉斯平滑计算条件概率
    p_stage = (word_fre + alpha) / total_words_per_class

    return dicts, p_stage, p_c


def test_TF(data_x, data_y, dicts, p_stage, p_c):
    """
    测试准确率
    """
    # 计算ln P(c)
    ln_p_c = np.log(p_c)
    # 计算ln P(w_i|c)
    ln_p_s = np.log(p_stage)
    # 计算准确率
    count = 0
    for x, y in zip(data_x, data_y):
        # 计算对应的预测值
        p = np.zeros(4)
        # 遍历每个类别
        for c in range(4):
            # 初始化为先验概率的对数
            p[c] = ln_p_c[0, c]
            # 遍历文档中的每个词
            for word in x:
                # 只考虑在词典中出现的词
                if word in dicts:
                    word_idx = dicts[word]
                    p[c] += ln_p_s[word_idx, c]
        
        if np.argmax(p) == y:
            count += 1
    print('Accuracy: {}/{} {:.2f}%'.format(count, len(data_y), 100*count/len(data_y)))


def train_B(data_x, data_y):
    """
    Bernoulli朴素贝叶斯训练
    :param data_x:训练数据
    :param data_y:真值
    """
    # 构建词典，用于生成统计矩阵
    dicts = words2dic(data_x)
    
    # 创建文档词频矩阵（只记录词是否出现，不记录次数）
    word_fre = np.zeros((len(dicts), 4), dtype=np.int32)
    
    # n(c, text) 每类下的句总数
    sent_fre = np.zeros((1, 4), dtype=np.int32)
    
    # 更新矩阵
    for x, y in zip(data_x, data_y):
        # 将文档中的词去重，只记录是否出现
        unique_words = set(x)
        for word in unique_words:
            word_fre[dicts[word], y] += 1
        sent_fre[0, y] += 1
    
    # 计算P(c) - 先验概率
    total_docs = len(data_y)
    p_c = sent_fre / total_docs
    
    # 计算P(d_?|c)，使用拉普拉斯平滑
    alpha = 1
    p_stage = (word_fre + alpha) / (sent_fre + 2 * alpha)
    
    return dicts, p_stage, p_c


def test_B(data_x, data_y, dicts, p_stage, p_c):
    """
    Bernoulli朴素贝叶斯测试（优化版本）
    """
    # 计算ln P(c)
    ln_p_c = np.log(p_c)
    # 计算ln P(w_i|c)和ln(1-P(w_i|c))
    ln_p_s = np.log(p_stage)
    ln_p_not_s = np.log(1 - p_stage)
    
    # 预计算每个类别的总对数概率（词不出现的情况）
    # 这是文档中不包含任何词时的基础概率
    total_not_present = np.sum(ln_p_not_s, axis=0)
    
    # 计算准确率
    count = 0
    for x, y in zip(data_x, data_y):
        # 将文档中的词去重
        unique_words = set(x)
        # 初始化概率为：先验概率 + 所有词都不出现的概率
        p = ln_p_c[0].copy() + total_not_present
        
        # 只处理文档中出现的词
        for word in unique_words:
            if word in dicts:
                idx = dicts[word]
                # 对于出现的词，我们需要减去"词不出现"的概率，再加上"词出现"的概率
                p += (ln_p_s[idx] - ln_p_not_s[idx])
        
        if np.argmax(p) == y:
            count += 1
    
    print('Accuracy: {}/{} {:.2f}%'.format(count, len(data_y), 100 * count / len(data_y)))


if __name__ == '__main__':
    '''超参数设置'''
    # 单词还原方法
    type_re = ['stemmer', 'lemmatizer'][0]
    # 训练方法
    #type_train = ['TF', 'Bernoulli'][0]
    type_train = ['TF', 'Bernoulli'][1]

    print('训练方法: {}'.format(type_train))
    print('还原方法: {}'.format(type_re))

    '''读取训练数据并进行预处理'''
    train_x, train_y = load('./data/news_category_train_mini.csv', type_re)
    test_x, test_y = load('./data/news_category_test_mini.csv', type_re)
    print('load success')

    '''开始训练'''
    if type_train == 'TF':
        dictionary, p_stage, p_c = train_TF(train_x, train_y)
    elif type_train == 'Bernoulli':
        dictionary, p_stage, p_c = train_B(train_x, train_y)

    '''计算准确率'''
    if type_train == 'TF':
        test_TF(train_x, train_y, dictionary, p_stage, p_c)
        test_TF(test_x, test_y, dictionary, p_stage, p_c)
    elif type_train == 'Bernoulli':
        test_B(train_x, train_y, dictionary, p_stage, p_c)
        test_B(test_x, test_y, dictionary, p_stage, p_c)

