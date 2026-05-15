"""
演示boosting中GBDT 处理泰坦尼克号数据
GBDT梯度提升树
    通过拟合负梯度来获取一个强学习器
    思路：
        1.采用所有目标值的均值，作为第一个学习器的预测值
        2.目标值-预测值=负梯度（残差）该（列）值作为第二个学习器的目标值
        3.针对于第一个学习器，依次计算每个分割点的 最小平方和， 找到最佳分割点；至此，第一个弱学习器构建完成
        4.把上述分割点带入第二个学习器，以此分割点为界限，计算两侧的均值分别作为其预测值
        5.计算第二个弱学习器的负梯度，分割点；至此第二个弱学习器搭建完毕

"""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
#1.读取数据
df=pd.read_csv('data/titanic_train.csv')
# df.info()

#2.数据处理
x=df[['Pclass','Sex','Age']].copy()
y=df['Survived'].copy()
#处理age列缺失
x['Age'].fillna(x['Age'].mean(),inplace=True)
#热编码处理字符串类型
x=pd.get_dummies(x)
#切割测试集和训练集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)




#3.特征工程

#4.模型训练，预测，评估
#场景1.单个决策树
estimator1 = DecisionTreeClassifier()
estimator1.fit(x_train, y_train)
y_pred = estimator1.predict(x_test)
print(f'单个决策树的预测值为{y_pred}')
print(f'单个决策树的分类评估报告为\n{classification_report(y_test, y_pred)}')
print('-'*23)
#场景2梯度提升树
estimator2 = GradientBoostingClassifier()
estimator2.fit(x_train, y_train)
y_pred = estimator2.predict(x_test)
print(f'梯度提升树的预测值为{y_pred}')
print(f'梯度提升树的分类评估报告为\n{classification_report(y_test, y_pred)}')

#场景3 针对于GBDT模型参数优化
#4.1定义模型可选参数
param_dict={
    'max_depth':[3,4,5,6],
    'n_estimators':[80,90,100,110],
    'learning_rate':[0.1,0.6,0.7]
}
#创建梯度提升树模型对象
estimator3 = GradientBoostingClassifier()
estimator4 = GridSearchCV(estimator3,param_dict,cv=2)
estimator4.fit(x_train, y_train)
#网格搜索后的准确率
print(f'网格搜索后的准确率{estimator4.best_score_}')
print(f'最优模型参数{estimator4.best_params_}')









