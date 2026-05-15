"""
原理：把线性回归处理后的预测值，通过sigmoid函数映射到0 1  之间
损失函数：极大似然函数的 复数形式
"""
#导包
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression   #逻辑回归
from sklearn.model_selection import train_test_split    #
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


#1.加载数据
data = pd.read_csv('data/breast-cancer-wisconsin.csv')
#data.info()   #查看信息

#2.数据处理
#2.1 把？替换成np.nan(参1 被替换的值  参2 替换成的值  参3 是否修改原数据默认是否)
data.replace(to_replace='?', value=np.nan, inplace=True)
#2.2 缺失值处理
data.dropna(axis=0,inplace=True) #axis=0表示，删除包含缺失值的行。  inplace是否修改原数据默认是否
#2.3 打印处理后数据
#data.info()

#3特征工程
#3.1特征提取，特征和标签
x=data.iloc[:,1:-1]  #按照行号，列索引获取数据 ：表示所有行   1：-1表示从第一列到倒数第二列
y=data.iloc[:,-1]    #获取最后一列
#3.2查看特征
# print(x[:5])
# print(y[:5])
# print(x.shape)
# print(y.shape)
#3.3切割训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
#3.4特征工程
#3.4.1创建标准化对象
transfer=StandardScaler()
#3.4.2对训练集和测试集进行标准化
x_train=transfer.fit_transform(x_train)
x_test=transfer.transform(x_test)

#4.1模型训练
estimator=LogisticRegression()
#4.2模型训练
estimator.fit(x_train,y_train)


#5.模型预测
y_pred=estimator.predict(x_test)
print(f"预测值为{y_pred}")

#6.模型评估
#正确率    预测对的/样本总数
print(f"预测前评估，正确率{estimator.score(x_test,y_test)}")
print(f"预测后评估,正确率{accuracy_score(y_test,y_pred)}")

#逻辑回归用准确率（正确率）结果不精准，因为逻辑回归主要用于2分类 即：是A还是B 不能说95%的A，5%的B， 没有意义
#所以要通过混淆矩阵 即精确率，召回率，F1值 ROC曲线，AUC值















