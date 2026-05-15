"""
XGBoost 极限梯度提升树
    概述：
        底层采用打分函数决定是否分支
    原理：
        Gain值=分支前打分-（分支后左子树打分+分支后右子树打分）
        如果Gain>0,则考虑分支，否则不考虑分支

"""
import numpy as np
import pandas as pd
import joblib                                                   #保存模型
import xgboost
import xgboost as xgb                               #极限梯度提升树对象
from collections import Counter                                 #统计数据
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold        #分层K折交叉验证  类似于cv=折数
from sklearn.utils import class_weight                          #类权重，平衡权重

#1.定义函数 ，对数据拆分成 训练集和测试集，并存储到csv文件中
def dm01_data_split():
    #1.加载数据
    df=pd.read_csv('data/红酒品质分类.csv')
    #2.查看
    # df.info()
    #3.抽取特征和标签
    x=df.iloc[:,:-1]
    y=df.iloc[:,-1]-3   #将范围从3-8  变成  0-5
    #4.查看数据
    # print(x[:5])
    # print(y[:5])
    # print(f'查看标签结果是否均衡{Counter(y)}')
    #5.切分训练集测试集
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0,stratify=y)   #参考y标签同步
    #6.把上述 训练集特征和标签拼到一起，测试集特征和标签拼到一起
    df_train=pd.concat([x_train,y_train],axis=1).to_csv('data/红酒品质分类_train.csv',index=False)   #axis=1是列拼接  默认0是行拼接
    df_test=pd.concat([x_test,y_test],axis=1).to_csv('data/红酒品质分类_test.csv',index=False)
#2.定义函数，训练模型并且保存模型
def dm02_train_model():
    #1.读取训练集和测试集
    train_data=pd.read_csv('data/红酒品质分类_train.csv')
    test_data=pd.read_csv('data/红酒品质分类_test.csv')
    #2.提取特征和标签
    x_train=train_data.iloc[:,:-1]
    y_train=train_data.iloc[:,-1]
    x_test=test_data.iloc[:,:-1]
    y_test=test_data.iloc[:,-1]
    #3.创建模型对象
    estimator=xgb.XGBClassifier(
        max_depth=5,
        learning_rate=0.1,
        n_estimators=100,
        random_state=0,
        objective='multi:softmax',  #多分类
    )
    #加入平衡权重，因为数据集不均衡
    #参1 平衡权重  参2标签数据（参考标签数据来平衡权重）
    sample_weights=class_weight.compute_sample_weight('balanced',y_train)
    #4.模型训练
    estimator.fit(x_train,y_train,sample_weight=sample_weights)
    #5.模型评估
    print(f'准确率为{estimator.score(x_test,y_test)}')
    #6.保存模型
    joblib.dump(estimator, 'data/model/xgboost.pkl')

#3.定义函数使用模型
def dm03_use_model():
    #1.读取训练集和测试集
    train_data=pd.read_csv('data/红酒品质分类_train.csv')
    test_data=pd.read_csv('data/红酒品质分类_test.csv')
    #2.提取特征和标签
    x_train=train_data.iloc[:,:-1]
    y_train=train_data.iloc[:,-1]
    x_test=test_data.iloc[:,:-1]
    y_test=test_data.iloc[:,-1]
    #3.加载模型
    estimator=joblib.load('data/model/xgboost.pkl')
    #4.创建网格搜索＋交叉验证，结合分层采样数据，找模型最优参数
    #4.1 定义变量
    param_dict={'max_depth':[7,9,11],'n_estimators':[120,150],'learning_rate':[0.01,0.1]}
    #4.2创建分层采样数据对象
    #参1.折数 参2.是否打乱数据 参3 随机种子
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    #4.3创建cv
    gs_estimator=GridSearchCV(estimator=estimator, param_grid=param_dict, cv=skf)
    #5模型训练
    gs_estimator.fit(x_train,y_train)
    #6.模型预测
    y_pred=gs_estimator.predict(x_test)
    print(f'预测值为{y_pred}')
    #7.打印模型评估系数
    print(f'模型最优系数为{gs_estimator.best_params_}')
    print(f'最优评分{gs_estimator.best_score_}')









#4.测试
if __name__=='__main__':
    #dm01_data_split()
    # dm02_train_model()
    dm03_use_model()

















