from sklearn.datasets import load_iris                 #加载鸢尾花数据集
from sklearn.model_selection import train_test_split   #分割测试集和训练集
from sklearn.neighbors import KNeighborsClassifier     #KNN分类
from sklearn.metrics import accuracy_score             #模型评估

from sklearn.preprocessing import StandardScaler
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')
# 导入库（验证是否安装成功）
import matplotlib.pyplot as plt


# 定义函数，加载鸢尾花
def dom1_irisload():
    #1.加载数据集
    iris_data = load_iris()
    #2.查看数据
    #print(iris_data)
    #print(f"数据类型为{type(iris_data)}")                   #字典形态
    # 3.查看数据集所有的键
    # print(iris_data.keys())
    # print(f"样本为{iris_data.data[:5]}")                    #查看样本，只看前五条
    # #print(f"标签为{iris_data.target}")
    # print(f"标签名称为{iris_data.target_names}")             #查看标签分类，为['setosa' 'versicolor' 'virginica']
    # #print(f"解释为{iris_data.DESCR}")
    # print(f"样本特征名称为{iris_data.feature_names}")         #查看特征，特征名称为['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

# 2. 定义函数，绘制散点图
def dom2_irisload():
    #1.加载数据集
    iris_data = load_iris()
    #2.把鸢尾花数据集封装成   DataFrame对象   seaborn可视化需要 DataFrame对象
    iris_df=pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    #给DF对象新增标签列
    iris_df['lable']=iris_data.target
    # print(iris_df)
    #4. 通过seaborn绘制散点图
    #参1：数据集，参2：x轴，参3：y轴，参4：分组字段，参5：是否显示拟合线
    sns.lmplot(data=iris_df,x='sepal length (cm)',y='sepal width (cm)',hue='lable',fit_reg=False)
    #5. 设置标题
    plt.title("iris dataset")
    #6.出图
    plt.show()

#3. 定义函数，切分训练集与测试集
def dom3_irisload():
    #1. 加载数据集
    iris_data = load_iris()
    #2.数据预处理：从150条数据中，按照8：2 的比例拆分训练集与测试集
    #参1：特征数据，参2：标签数据，参3：测试集分割比例，参4：随机种子（种子一样，每次划分的随机数据集都是一样的）
    #返回值：训练集特征，测试集特征，训练集标签，测试集标签
    x_train,x_test,y_train,y_test=train_test_split(iris_data.data, iris_data.target,test_size=0.2,random_state=0)
    #3.打印切割后的结果
    print(f"训练集特征{x_train},个数为{len(x_train)}, 测试集特征{x_test},个数为{len(x_test)},训练集标签{y_train},个数为{len(y_train)}, 测试集标签{y_test},个数为{len(y_test)}")

# 4.定义函数，实现完整案例：加载数据，数据预处理，特征工程，模型训练，模型评估，模型预测
def dom4_iris_evaluate_test():
    #1.加载数据集
    iris_data = load_iris()
    #2.数据预处理：把150条数据按照8：2切割为训练集和测试集
    x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.2,random_state=0)
    #3.特征工程：标准化处理
    transfer = StandardScaler()
    # fit_transform：兼具fit和transform的功能，即，训练，转化，该函数适用于：第一次标准化的时候，一般用于处理训练集
    x_train=transfer.fit_transform(x_train)
    #transferm：只有转换，该函数适用于对测试集进行标准化，重复运用标准化时，一般用于对测试集进行标准化
    x_test=transfer.transform(x_test)
    #4.模型训练
    #4.1 创建模型
    estimator = KNeighborsClassifier(n_neighbors=3)
    #4.2 具体训练模型
    estimator.fit(x_train,y_train)
    #5模型预测
    #5.1 对刚才切分的30条测试集
    y_pred = estimator.predict(x_test)
    #5.2 打印测试结果
    print(f"预测结果为{y_pred}")

    #5.3 对新的数据集进行预测（150条之外的）
    my_data=[[7.8,2.1,3.9,1.6]]
    #5.4 进行标准化
    my_data=transfer.transform(my_data)
    #5.5 模型预测
    y_pred_my_data = estimator.predict(my_data)
    print(f"预测值为{y_pred_my_data}")

# 5. 模型评估
    #1 直接评分：基于训练集特征和训练集标签
    print(f"正确率（准确率）；{estimator.score(x_train,y_train)}")  #将训练集放入模型中，产生标签与训练集标签对比
    #2 基于测试集特征和测试集预测结果
    print(f"正确率（准确率）：{accuracy_score(y_test,y_pred)}")  # 将测试集结果与测试集标签比较
if __name__ == '__main__':
    #dom1_irisload()
    #dom2_irisload()
    #dom3_irisload()
    dom4_iris_evaluate_test()










