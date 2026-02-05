import pandas as pd
import numpy as np

# 1. 读取上传的 CSV 文件
# 确保文件名为 'ieee30_line_data.csv' 且位于当前目录下
df = pd.read_csv('ieee30_line_data.csv')

print(f"成功读取数据，共包含 {len(df)} 条线路信息。")

# 系统参数
num_buses = 30  # IEEE 30 节点系统
num_lines = len(df)

# 2. 构建节点电纳矩阵 B (Susceptance Matrix)
# B 矩阵大小为 30x30
B = np.zeros((num_buses, num_buses))

for index, row in df.iterrows():
    # 节点编号从 1 开始，转换为 0 开始的索引
    k = int(row['From_Bus']) - 1
    m = int(row['To_Bus']) - 1
    x = row['Reactance_X_pu']
    
    # 忽略电抗为 0 的情况（避免除零错误）
    if x == 0:
        continue
        
    b_km = 1.0 / x  # 电纳 = 1 / 电抗
    
    # 非对角元素 B_km = -b_km
    B[k, m] -= b_km
    B[m, k] -= b_km
    
    # 对角元素 B_kk = sum(b_km)
    B[k, k] += b_km
    B[m, m] += b_km

# 3. 计算节点阻抗矩阵 X (Reactance Matrix)
# 选取节点 1 (索引 0) 为平衡节点 (Reference Bus)
ref_bus_index = 0

# 降阶：删除平衡节点对应的行和列
B_prime = np.delete(B, ref_bus_index, axis=0)
B_prime = np.delete(B_prime, ref_bus_index, axis=1)

# 求逆：计算 B_prime 的逆矩阵
try:
    X_prime = np.linalg.inv(B_prime)
    print("矩阵求逆成功！(系统连通性正常)")
except np.linalg.LinAlgError:
    print("错误：矩阵奇异，无法求逆。请再次检查 CSV 数据是否完整。")
    exit()

# 恢复完整维度：将求得的 X_prime 填回 30x30 的 X_bus 矩阵中
# 平衡节点所在的行和列补 0
X_bus = np.zeros((num_buses, num_buses))
X_bus[1:, 1:] = X_prime

# 4. 计算转移因子 (GSDF)
# 公式: GSDF_{l, i} = (X_{ki} - X_{mi}) / x_{km}
# l: 线路索引, i: 注入节点索引, k/m: 线路两端节点

# 创建一个 DataFrame 来存储结果
# 行索引为线路，列索引为发电节点
gsdf_matrix = np.zeros((num_lines, num_buses))

for index, row in df.iterrows():
    line_idx = index
    k = int(row['From_Bus']) - 1
    m = int(row['To_Bus']) - 1
    x_km = row['Reactance_X_pu']
    
    for i in range(num_buses):
        # 获取节点电抗矩阵中的对应元素
        X_ki = X_bus[k, i]
        X_mi = X_bus[m, i]
        
        # 计算转移因子
        gsdf_matrix[line_idx, i] = (X_ki - X_mi) / x_km

# 5. 结果整理与展示
# 将结果转换为 DataFrame
columns = [f'Gen_Bus_{i+1}' for i in range(num_buses)]
index = [f'Line {row["Line_ID"]} ({int(row["From_Bus"])}-{int(row["To_Bus"])})' for _, row in df.iterrows()]
gsdf_df = pd.DataFrame(gsdf_matrix, index=index, columns=columns)

# 打印部分结果示例 (例如：查看节点 2 发电对各线路的影响)
print("\n=== 计算结果示例：节点 2 (Gen_Bus_2) 的注入对前 10 条线路潮流的影响 ===")
print(gsdf_df['Gen_Bus_2'].head(10))

# 导出结果到 CSV 文件 
gsdf_df.to_csv('ieee30_gsdf_results.csv')
print("\n完整计算结果已保存至 'ieee30_gsdf_results.csv'")