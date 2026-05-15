"""
通过逻辑回归，针对电信用户数据建模，进行流失预测分析
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # 强制换一个画图后端
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report #准确率，精确率，召回率，F1值，分类评估报告



#1定义函数，演示数据预处理
def dm01_data_preprocess():
    #1读取csv文件
    churn_df=pd.read_csv('data/churn.csv')
    #2查看数据集
    #churn_df.info()
    # print(churn_df.head(5))
    #3.因为churn和gender列是字符，所以需要进行 one-hot编码（热编码处理）
    churn_df=pd.get_dummies(churn_df,columns=['Churn','gender'])
    #4查看处理后数据集
    # churn_df.info()
    # print(churn_df.head(5))
    #5.删除one-hot处理后重复意思的列
    churn_df.drop(['Churn_No','gender_Male'],axis=1,inplace=True)  #axis=1表示删除列，inplace是直接修改数据
    # churn_df.info()
    # print(churn_df.head(5))
    #6.修改列名，将Churn_Yes改为flag充当标签列
    churn_df.rename(columns={'Churn_Yes':'flag'},inplace=True)
    churn_df.info()
    print(churn_df.head(5))


#2定义函数，演示数据可视化
def dm02_data_visualization():
    # 1读取csv文件
    churn_df = pd.read_csv('data/churn.csv')
    # 3.因为churn和gender列是字符，所以需要进行 one-hot编码（热编码处理）
    churn_df = pd.get_dummies(churn_df, columns=['Churn', 'gender'])
    # 5.删除one-hot处理后重复意思的列
    churn_df.drop(['Churn_No', 'gender_Male'], axis=1, inplace=True)  # axis=1表示删除列，inplace是直接修改数据
    # 6.修改列名，将Churn_Yes改为flag充当标签列
    churn_df.rename(columns={'Churn_Yes': 'flag'}, inplace=True)
    # 7.查看列名，方便提取特征
    #print(churn_df.columns)
    """
    ['Partner_att', 'Dependents_att', 'landline', 'internet_att',
       'internet_other', 'StreamingTV', 'StreamingMovies', 'Contract_Month',
       'Contract_1YR', 'PaymentBank', 'PaymentCreditcard', 'PaymentElectronic',
       'MonthlyCharges', 'TotalCharges', 'flag', 'gender_Female'],
      dtype='object'
    """
    #8.数据的可视化，绘制 计数柱状图
    #参1 数据集  参2 x轴的列名（月度会员） 参3 hue表示分组，根据分组进行绘制，这里表示  是否流失
    sns.countplot(data=churn_df,x='Contract_Month',hue='flag')
    plt.show()


#3.定义函数，演示逻辑回归算法的模型训练，预测，评估
def dm03_logistic_regression():
    # 1加载数据  读取csv文件
    churn_df = pd.read_csv('data/churn.csv')

    #2 数据预处理
    # 2.1因为churn和gender列是字符，所以需要进行 one-hot编码（热编码处理）
    churn_df = pd.get_dummies(churn_df, columns=['Churn', 'gender'])
    # 2.2.删除one-hot处理后重复意思的列
    churn_df.drop(['Churn_No', 'gender_Male'], axis=1, inplace=True)  # axis=1表示删除列，inplace是直接修改数据
    # 2.3.修改列名，将Churn_Yes改为flag充当标签列
    churn_df.rename(columns={'Churn_Yes': 'flag'}, inplace=True)
    # 2.4提取特征列和标签列
    x=churn_df[['Contract_Month','internet_other','PaymentElectronic']]
    y=churn_df['flag']
    #2.5划分测试集和训练集
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

    #3.特征工程

    #4.模型训练
    #4.1 创建模型对象
    estimator = LogisticRegression()
    #4.2 模型训练
    estimator.fit(x_train, y_train)

    #5.模型预测
    y_pred = estimator.predict(x_test)
    print(y_pred)

    #6.模型评估
    print(f"准确率{estimator.score(x_test, y_test)}")  #预测前
    print(f"准确率{accuracy_score(y_test, y_pred)}")   #预测后
    print(f"精确率{precision_score(y_test, y_pred)}")
    print(f"召回率{recall_score(y_test, y_pred)}")
    print(f"f1_score(y_test, y_pred) = {f1_score(y_test, y_pred)}")
    #macro avg:宏平均：逐个计算每个类的精确率，再求平均（不考虑样本权重直接求平均） 适用于：数据均衡的情况
    #weighted 样本权重平均
    print(f"分类评估报告{classification_report(y_test, y_pred)}")




#4测试
if __name__ == '__main__':
    #dm01_data_preprocess()
    #dm02_data_visualization()
    dm03_logistic_regression()

