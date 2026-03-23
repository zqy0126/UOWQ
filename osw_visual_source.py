import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# =========================
# 通用函数
# =========================
def build_heatmap_matrix(values):
    """values: (n, n-1) -> mat: (n, n) 对角线0，其余按顺序填"""
    n = values.shape[0]
    mat = np.zeros((n, n))
    for i in range(n):
        j_idx = [j for j in range(n) if j != i]
        mat[i, j_idx] = values[i]
    return mat

def draw(mat, labels, cmap, filename, title=None):
    plt.figure(figsize=(4, 3))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap=cmap,
                xticklabels=labels, yticklabels=labels, square=True)
    if title:
        plt.title(title)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.show()

# =========================
# 1) OfficeHome (10-shot + 5-shot) —— 只改文件名
# =========================
labels_officehome = ['Ar', 'Cl', 'Pr', 'Rw']

# alphas_5 = np.array([
#     [0.34066314,0.33015512,0.32918175],
#     [0.22812793,0.36330812,0.40856395],
#     [0.22161218,0.37048195,0.40790588],
#     [0.22442247,0.35369808,0.42187945],
# ])
# ls_5 = np.array([
#     [0.5047, 0.4809, 0.4888],
#     [0.5992, 0.5232, 0.5997],
#     [0.4531, 0.4223, 0.4661],
#     [0.0828, 0.0727, 0.0853],
# ])

# draw(build_heatmap_matrix(alphas_10), labels_officehome, "YlOrRd", "officehome_alpha_10shot.pdf")
# draw(build_heatmap_matrix(ls_10),     labels_officehome, "Blues",  "officehome_l_10shot.pdf")
# draw(build_heatmap_matrix(alphas_5),  labels_officehome, "OrRd", "officehome_alpha_0.5source.pdf")
# draw(build_heatmap_matrix(ls_5),      labels_officehome, "GnBu",  "officehome_l_0.5source.pdf")


# =========================
# 2) DomainNet (5-shot) —— 追加两张图
#    注意：你没给 domain 名称顺序，我这里先用 D1~D6
#    如果你要用真实域名，把 labels_domainnet 改成你自己的顺序即可
# =========================
labels_domainnet = ['C','I','P','Q','R','S']  # <- 你想用 clipart/infograph/... 就改这里

# 2026-01-19 11:10:45,830 - root - INFO - alpha: [1.66908252e-01 1.19555055e-02 3.07431115e-01 5.13705084e-01
#  4.33004791e-08]
# 2026-01-19 11:10:45,831 - root - INFO - inv_N: tensor([2.5508e-05, 2.3420e-05, 1.6462e-05, 7.1223e-06, 1.7717e-05],
#        device='cuda:0')
# 2026-01-19 11:10:45,831 - root - INFO - in_splits_num: [39203, 42698, 60745, 1725, 140404, 56444]
# 2026-01-19 11:10:45,831 - root - INFO - l: tensor([1.4927e-01, 9.8168e-03, 1.7744e-01, 1.2828e-01, 2.6896e-08],

alphas_dn_10 = np.array([
    [0.13229202, 0.22112204, 0.02988078, 0.51171494, 0.10499022],
    [0.126669843, 0.292498769, 0.00000122409083, 0.504607239, 0.0762229245],
    [0.136474485, 0.130384045, 0.0000000922209324, 0.697405301, 0.0357360758],
    [0.0505960209, 0.137316064, 0.332477873, 0.479609735, 0.000000307403099],
    [0.19840484, 0.18184137, 0.29503862, 0.06588592, 0.25882925],
    [0.120150865, 0.0974028482, 0.257373137, 0.00000368190182, 0.525069468],
])

ls_dn_10 = np.array([
    [0.1179, 0.1386, 0.0082, 0.1387, 0.0708],
    [0.11858, 0.17672, 0.00000032554, 0.13190, 0.049561],
    [0.11785, 0.10337, 0.000000022623, 0.16815, 0.021433],
    [0.038507, 0.095952, 0.16330, 0.10192, 0.00000016249],
    [0.1389, 0.1169, 0.1333, 0.0131, 0.1259],
    [0.10672, 0.07943, 0.14753, 0.000000929, 0.13021],
])

alphas_dn_5 = np.array([
    [0.12074448, 0.19390404, 0.12339915, 0.44795377, 0.11399856],
    [0.11968126, 0.24136993, 0.05982189, 0.46686986, 0.11225706],
    [0.12729779, 0.12870202, 0.07108071, 0.57796561, 0.09495386],
    [0.08685770, 0.13772987, 0.27083982, 0.47108830, 0.03348431],
    [0.16254347, 0.16295450, 0.25442631, 0.20023815, 0.21983757],
    [0.11725338, 0.11086746, 0.22504544, 0.06279299, 0.48404073],
])

ls_dn_5 = np.array([
    [0.1935, 0.2185, 0.0612, 0.2183, 0.1382],
    [0.1988, 0.2587, 0.0282, 0.2165, 0.1295],
    [0.1944, 0.1804, 0.0308, 0.2464, 0.1007],
    [0.1190, 0.1733, 0.2396, 0.1803, 0.0319],
    [0.2058, 0.1895, 0.2079, 0.0720, 0.1933],
    [0.1859, 0.1614, 0.2302, 0.0283, 0.2142],
])

draw(build_heatmap_matrix(alphas_dn_5), labels_domainnet, "OrRd", "domainnet_alpha_0_5_source.pdf")
draw(build_heatmap_matrix(ls_dn_5),     labels_domainnet, "GnBu",  "domainnet_l_0_5_source.pdf")
draw(build_heatmap_matrix(alphas_dn_10), labels_domainnet, "YlOrRd", "domainnet_alpha_1_0_source.pdf")
draw(build_heatmap_matrix(ls_dn_10),     labels_domainnet, "Blues",  "domainnet_l_1_0_source.pdf")

alphas_oh_10 = np.array([
    [0.28238094, 0.28636018, 0.43125888],
    [0.29195868, 0.26694041, 0.44110091],
    [0.28294690, 0.22801985, 0.48903324],
    [0.30726134, 0.34182699, 0.35091167],
])

ls_oh_10 = np.array([
    [0.1249, 0.1245, 0.1911],
    [0.1832, 0.0918, 0.1547],
    [0.1784, 0.0802, 0.1724],
    [0.1911, 0.1185, 0.1197],
])

alphas_oh_5 = np.array([
    [0.30584545, 0.31104244, 0.38311210],
    [0.25572492, 0.32787715, 0.41639793],
    [0.25210248, 0.30462584, 0.44327168],
    [0.26318372, 0.36420590, 0.37261038],
])

ls_oh_5 = np.array([
    [0.2352, 0.2352, 0.2953],
    [0.2812, 0.1976, 0.2559],
    [0.2775, 0.1870, 0.2727],
    [0.2877, 0.2220, 0.2233],
])

draw(build_heatmap_matrix(alphas_oh_5), labels_officehome, "OrRd", "officehome_alpha_0_5_source.pdf")
draw(build_heatmap_matrix(ls_oh_5),     labels_officehome, "GnBu",  "officehome_l_0_5_source.pdf")
draw(build_heatmap_matrix(alphas_oh_10), labels_officehome, "YlOrRd", "officehome_alpha_1_0_source.pdf")
draw(build_heatmap_matrix(ls_oh_10),     labels_officehome, "Blues",  "officehome_l_1_0_source.pdf")