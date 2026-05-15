'''
把数据映射到据均值为0，方差为1的正态分布
x= （当前值-该列平均值）/该列标准差

'''
# 导入包

from sklearn.preprocessing import StandardScaler  #标准化

#准备数据集
x_train = [[90,2,10,40],
           [60,4,15,45],
           [75,3,13,46],]
# 创建标准化对象
transfer=StandardScaler()
#对原数据进行归一化处理
x_train_new=transfer.fit_transform(x_train)
print(x_train_new)
# 打印均值和方差
print(f"均值为{transfer.mean_},方差为{transfer.var_}")



