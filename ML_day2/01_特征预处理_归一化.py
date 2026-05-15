'''
归一化目的：防止因为单位问题，导致特征列方差值较大
公式 x=（当前值-该列最小值）/（最大值-最小值）
    x'=x*(mx-mi)+mi # 把值映射到非0-1之间
弊端：容易受到极端值影响

'''
# 导入包

from sklearn.preprocessing import MinMaxScaler  #归一化

#准备数据集
x_train = [[90,2,10,40],
           [60,4,15,45],
           [75,3,13,46],]
# 创建归一化对象
transfer=MinMaxScaler()
#对原数据进行归一化处理
x_train_new=transfer.fit_transform(x_train)

print(x_train_new)  


