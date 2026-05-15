"""
通过朴素贝叶斯算法实现商品案例分析


"""




import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import jieba                                                    #分词
from sklearn.feature_extraction.text import CountVectorizer     #词频统计
from sklearn.naive_bayes import MultinomialNB
#1.读取数据
df=pd.read_csv('data/书籍评价.csv',encoding='gbk')
# df.info()

#2.数据预处理
#2.1添加标签列（0，1）为好评和差评
df['lables'] =np.where(df['评价']=='好评',1,0)
# print(df)
#2.2抽取lables列作为标签
y=df['lables']
#2.3演示jieba分词
# print(jieba.lcut())
#2.4对内容做分词
# comment_list=[jieba.lcut(line) for line in df['内容']]
# print(comment_list)
#2.5将列表套列表转换成列表套字符串
comment_list=[','.join(jieba.lcut(line)) for line in df['内容']]
# print(comment_list)
#2.6加载 停用词列表 即：里面的词不需要参加模型训练
with open('data/stopwords.txt','r',encoding='utf-8') as src_f:
    #一次读取所有内容
    stopwordlist=src_f.readlines()
    #删除所有\n
    stopwordlist=[line.strip() for line in stopwordlist]
    #对停用词列表去重
    stopwordlist=list(set(stopwordlist))
    # print(stopwordlist)
#2.7创建向量化对象，从comment_list中删除停用词
transfer=CountVectorizer(stop_words=stopwordlist)
#2.8.统计词频矩阵
x=transfer.fit(comment_list)
#x的格式：[[第1条评论的切词分布，有就是1，没有就是0]]
x=transfer.transform(comment_list).toarray()
# print(x)
#2.9.因为只有13条数据，把前十条当训练集，后3条当测试集
x_train=x[:10]
y_train=y[:10]
x_test=x[10:]
y_test=y[10:]
#3.特征工程

#4模型训练
estimator=MultinomialNB()
estimator.fit(x_train,y_train)
#5模型预测
y_pred=estimator.predict(x_test)
print(y_pred)

