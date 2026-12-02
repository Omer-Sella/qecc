"""
This file implements codes from the paper "Degenerate Quantum LDPC Codes With Good Finite Length
Performance" by Pavel Panteleev and Gleb Kalachev

For polynomial arithmetic, we use the reedSolomon project: https://github.com/Omer-Sella/reedSolomon
or:
git@github.com:Omer-Sella/reedSolomon.git
There is no real need for it if you're just using the matrices.
I used the Reed Solomon code to verify the polynomials given in the paper, but I left it commented.

Then set an environment variable REEDSOLOMON to the root directory of the project.
"""

from qecc.arithmetic import polynomial
from scipy.linalg import circulant
import numpy as np

codes = {}
bbCodes = {}
"""
Generalized bicycle (GB) codes. The matrices
A and B have form A = (a(x)), B = (b(x)), so
here we specify the polynomials a(x), b(x), and the
circulant size l.
"""
#A1 [[254, 28, d]] code (l = 127), 14 <=d<= 20.
#a(x) = 1 + x15 + x20 + x28 + x66,
#b(x) = 1 + x58 + x59 + x100 + x121.
a_254_28 = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 
            0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
b_254_28 = [1] + [0]*57 + [1, 1] + [0]*40 + [1] + [0]*20 + [1]
a_254_28_padded = a_254_28 + [0]*(127 - len(a_254_28))
A1_A = circulant(a_254_28_padded)#.transpose()
b_254_28_padded = b_254_28 + [0]*(127 - len(b_254_28))
A1_B = circulant(b_254_28_padded)#.transpose()
A1_HX = np.hstack((A1_A, A1_B))
A1_HZ = np.hstack((A1_B.transpose(), A1_A.transpose()))
codes["A1_HX"] = A1_HX
codes["A1_HZ"] = A1_HZ
a_254_28.reverse()
a = polynomial(a_254_28)
#a.printValues()
b_254_28.reverse()
b = polynomial(b_254_28)
#b.printValues()

#A2 [[126, 28, 8]] code (l = 63).
#a(x) = 1 + x + x14 + x16 + x22,
a_126_28_8 = [1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,1]
a_126_28_8_padded = a_126_28_8 + [0]*(63 - len(a_126_28_8))
A2_A = circulant(a_126_28_8_padded).transpose()
#b(x) = 1 + x3 + x13 + x20 + x42.
b_126_28_8 = [1,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1]
b_126_28_8_padded = b_126_28_8 + [0]*(63 - len(b_126_28_8))
A2_B = circulant(b_126_28_8_padded).transpose()
#a_126_28_8.reverse()
#b_126_28_8.reverse()
#b = polynomial(b_126_28_8)
#b.printValues()
A2_HX = np.hstack((A2_A, A2_B))
A2_HZ = np.hstack((A2_B.transpose(), A2_A.transpose()))
codes["A2_HX"] = A2_HX
codes["A2_HZ"] = A2_HZ
# A3) [[48, 6, 8]] code (l = 24).
# a(x) = 1 + x2 + x8 + x15,
a_48_6_8 = [1,0,1,0,0,0,0,0,1,0,0,0,0,0,0,1]
a_48_6_8_padded = a_48_6_8 + [0]*(24 - len(a_48_6_8))
A3_A = circulant(a_48_6_8_padded).transpose()
# b(x) = 1 + x2 + x12 + x17.
b_48_6_8 = [1,0,1] + [0]*9 + [1] + [0]*4 + [1]
b_48_6_8_padded = b_48_6_8 + [0]*(24 - len(b_48_6_8))
A3_B = circulant(b_48_6_8_padded).transpose()

#a_48_6_8.reverse()
#a = polynomial(a_48_6_8)
#a.printValues()
#b_48_6_8.reverse()
#b = polynomial(b_48_6_8)
#b.printValues()
A3_HX = np.hstack((A3_A, A3_B))
A3_HZ = np.hstack((A3_B.transpose(), A3_A.transpose()))
codes["A3_HX"] = A3_HX
codes["A4_HZ"] = A3_HZ
# A4) [[46, 2, 9]] code (l = 23).
# a(x) = 1 + x5 + x8 + x12,
a_46_2_9 = [1,0,0,0,0,1,0,0,1,0,0,0,1]
a_46_2_9_padded = a_46_2_9 + [0]*(23 - len(a_46_2_9))
A4_A = circulant(a_46_2_9_padded).transpose()
# b(x) = 1 + x + x5 + x7
b_46_2_9 = [1,1,0,0,0,1,0,1]
b_46_2_9_padded = b_46_2_9 + [0]*(23 - len(b_46_2_9))
A4_B = circulant(b_46_2_9_padded).transpose()

A4_HX = np.hstack((A4_A, A4_B))
A4_HZ = np.hstack((A4_B.transpose(), A4_A.transpose()))
codes["A4_HX"] = A4_HX
codes["A4_HZ"] = A4_HZ
b_46_2_9.reverse()
b_46_2_9X = polynomial(b_46_2_9)
a_46_2_9.reverse()
a_46_2_9X = polynomial(a_46_2_9)
#a.printValues()

#b_46_2_9.reverse()  
#b = polynomial(b_46_2_9)
#b.printValues()

# A5) [[180, 10, d]] code (l = 90), 15 <= d <= 18.
# a(x) = 1 + x28 + x80 + x89,
a_180_10 = [1] + [0]*27 + [1] + [0]*51 + [1] + [0]*8 + [1]
a_180_10_padded = a_180_10 + [0]*(90 - len(a_180_10))
A5_A = circulant(a_180_10_padded).transpose()
# b(x) = 1 + x2 + x21 + x25.
b_180_10 = [1,0,1] + [0]*18 + [1] + [0]*3 + [1]
b_180_10_padded = b_180_10 + [0]*(90 - len(b_180_10))
A5_B = circulant(b_180_10_padded).transpose()

A5_HX = np.hstack((A5_A, A5_B))
A5_HZ = np.hstack((A5_B.transpose(), A5_A.transpose()))
codes["A5_HX"] = A5_HX
codes["A5_HZ"] =  A5_HZ
#a_180_10.reverse()
#a = polynomial(a_180_10)
#a.printValues()

#b_180_10.reverse()
#b = polynomial(b_180_10)     
#b.printValues()

#A6 [[900, 50, 15]] code (l = 450).
# a(x) = 1 + x97 + x372 + x425,
a_900_50_15 = [1] + [0]*96 + [1] + [0]*274 + [1] + [0]*52 + [1]
a_900_50_15_padded = a_900_50_15 + [0]*(450 - len(a_900_50_15))
A6_A = circulant(a_900_50_15_padded).transpose()
# b(x) = 1 + x50 + x265 + x390.
b_900_50_15 = [1] + [0]*49 + [1] + [0]*214 + [1] + [0]*124 + [1]
b_900_50_15_padded = b_900_50_15 + [0]*(450 - len(b_900_50_15))  
A6_B = circulant(b_900_50_15_padded).transpose()

A6_HX = np.hstack((A6_A, A6_B))
A6_HZ = np.hstack((A6_B.transpose(), A6_A.transpose()))
codes["A6_HX"] = A6_HX
codes["A6_HZ"] = A6_HZ
#a_900_50_15.reverse()    
#a = polynomial(a_900_50_15)
#a.printValues()

#b_900_50_15.reverse()
#b = polynomial(b_900_50_15)
#b.printValues()

"""
B. Generalized hypergraph product (GHP)
codes. Here the matrix B is diagonal; B = b(x)I_n,
where I_n is the n×n identity matrix over the ring
F^{<l>}_2.
"""
#B1 [[882, 24, d]] code, 18 <= d <= 24. The matrices
#HX and HZ are (3,6)-regular (l = 63).
#A =
#[
#x27 0 0 0 0 1 x54
#x54 x27 0 0 0 0 1
#1 x54 x27 0 0 0 0
#0 1 x54 x27 0 0 0
#0 0 1 x54 x27 0 0
#0 0 0 1 x54 x27 0
#0 0 0 0 1 x54 x27
#]
#B = (1 + x + x6)I7

"""
Hypergraph product (HP) codes. Each hy-
pergraph product code in our simulations is con-
structed from a single cyclic code defined by its
parity polynomial h(x) and the length l.
"""
# C1) [[7938, 578, 16]] code. The matrices HX and
# HZ are (5,10)-regular, and we have:
# ` = 63, h(x) = 1 + x3 + x34 + x41 + x57.
# C2) [[1922, 50, 16]] code. The matrices HX and
# HZ are (3,6)-regular, and we have:
# ` = 31, h(x) = 1 + x2 + x5.


"""
Bivariate Bicycle codes from High-threshold and low-overhead fault-tolerant quantum memory

4 BivariateBicyclequantumLDPCcodes
LetIℓ andSℓbethe identitymatrixandthecyclicshiftmatrixof sizeℓ×ℓrespectively. Thei-throwofSℓhasa
singlenonzeroentryequal tooneatthecolumni+1 (modℓ).Forexample,
S2= 0 1
1 0 and S3=


0 1 0
0 0 1
1 0 0

.
Considermatrices
x=Sℓ⊗Im and y=Iℓ⊗Sm.
Notethatxy=yxandxℓ=ym=Iℓm.ABBcodeisdefinedbyapairofmatrices
A=A1+A2+A3 and B=B1+B2+B3 (1)
whereeachmatrixAiandBj isapowerofxory.Hereandbelowtheadditionandmultiplicationofbinarymatrices
isperformedmodulotwo,unlessstatedotherwise. Thus,wealsoassumetheAi aredistinctandtheBj aredistinct
toavoidcancellationof terms. Forexample,onecouldchooseA=x3+y+y2andB=y3+x+x2. NotethatA
andBhaveexactlythreenon-zeroentries ineachrowandeachcolumn. Furthermore,AB=BAsincexy=yx.The
abovedatadefinesaBBLDPCcodedenotedQC(A,B)withlengthn=2ℓmandcheckmatrices
HX=[A|B] and HZ=BT|AT 

[[n,k,d]] NetEncoding
Rater ℓ,m A B
[[72,12,6]] 1/12 6,6 x3+y+y2 y3+x+x2
[[90,8,10]] 1/23 15,3 x9+y+y2 1+x2+x7
[[108,8,10]] 1/27 9,6 x3+y+y2 y3+x+x2
[[144,12,12]] 1/24 12,6 x3+y+y2 y3+x+x2
[[288,12,18]] 1/48 12,12 x3+y2+y7 y3+x+x2
[[360,12,≤24]] 1/60 30,6 x9+y+y2 y3+x25+x26
[[756,16,≤34]] 1/95 21,18 x3+y10+y17 y5+x3+x19
"""


def generateABmatrices(l,m, aX, aY, bX, bY):
     s_l = np.roll(np.eye(l), 1, axis = 1)
     s_m = np.roll(np.eye(m), 1, axis = 1)
     I_l = np.eye(l)
     I_m = np.eye(m)
     x = np.kron(s_l, I_m)
     y = np.kron(I_l, s_m)
     A = np.zeros(x.shape)
     B = np.zeros(y.shape)
     for p in aX:
          A = (A + (np.linalg.matrix_power(x, p) % 2) )%2
     for p in aY: 
          A = (A + (np.linalg.matrix_power(y, p) %2) )%2
     for p in bX:
          B = (B + (np.linalg.matrix_power(x, p) %2))%2
     for p in bY:
          B = (B + (np.linalg.matrix_power(y, p)%2) )%2
     return A, B

def generateBicycleCode(l,m, aX, aY, bX, bY):
     """
     Legacy. This function assumes that only monomials, i.e. homogenous terms of the form x^i or y^j.
     """
     A,B = generateABmatrices(l,m, aX, aY, bX, bY)
     H_X = np.hstack((A, B))
     H_Z = np.hstack((B.transpose(), A.transpose()))
     
     return H_X.astype(int), H_Z.astype(int)


def generateBBCodeFromListOfPowersNonHomogenous(l, m, a, b):
    """
    In this function we do not assume homogenous terms.
    a and b are lists of (xPower, yPower) pairs, e.g. 1 + x y^2 + x^3 is [(0, 0), (1, 2), (3, 0)]
    
    """
    s_l = np.roll(np.eye(l), 1, axis=1)
    s_m = np.roll(np.eye(m), 1, axis=1)
    x = np.kron(s_l, np.eye(m))
    y = np.kron(np.eye(l), s_m)
    A = np.zeros(x.shape)
    B = np.zeros(y.shape)
    for (i, j) in a:
        A = (A + np.linalg.matrix_power(x, i).dot( np.linalg.matrix_power(y, j))) % 2
    for (i, j) in b:
        B = (B + np.linalg.matrix_power(x, i).dot( np.linalg.matrix_power(y, j))) % 2
    H_X = np.hstack((A, B)).astype(int)
    H_Z = np.hstack((B.transpose(), A.transpose()))
    
    return A, B, H_X, H_Z


def generateBicycleCodeXY(l, m, a, b):
    A, B = generateABmatricesXY(l, m, a, b)
    H_X = np.hstack((A, B))
    H_Z = np.hstack((B.transpose(), A.transpose()))
    return H_X.astype(int), H_Z.astype(int)



aX_72_12_6 = [3]
aY_72_12_6 = [1, 2]
bX_72_12_6 = [1,2]
bY_72_12_6 = [3]
H_x_72_12_6, H_z_72_12_6 = generateBicycleCode(6, 6, aX_72_12_6, aY_72_12_6, bX_72_12_6, bY_72_12_6)
codes["Hx_72_12_6"] = H_x_72_12_6
codes["Hz_72_12_6"] = H_z_72_12_6
bbCodes["72_12_6"] = [H_x_72_12_6, H_x_72_12_6]

aX_90_8_10 = [9]
aY_90_8_10 = [1, 2]
bX_90_8_10 = [0, 2, 7]
bY_90_8_10 = []
Hx_90_8_10, Hz_90_8_10 = generateBicycleCode(15, 3, aX_90_8_10, aY_90_8_10, bX_90_8_10, bY_90_8_10)
codes["Hx_90_8_10"] = Hx_90_8_10
codes["Hz_90_8_10"] = Hz_90_8_10
bbCodes["90_8_10"] = [Hx_90_8_10, Hz_90_8_10]

aX_108_8_10 = [3]
aY_108_8_10 = [1, 2]
bX_108_8_10 = [1, 2]
bY_108_8_10 = [3]
HX_108_8_10, HZ_108_8_10 = generateBicycleCode(9, 6, aX_108_8_10, aY_108_8_10, bX_108_8_10, bY_108_8_10)
codes["Hx_108_8_10"] = HX_108_8_10
codes["Hz_108_8_10"] = HZ_108_8_10
bbCodes["108_8_10"] = [HX_108_8_10, HZ_108_8_10]

aX_144_12_12 = [3]
aY_144_12_12 = [1, 2]
bX_144_12_12 = [1, 2]
bY_144_12_12 = [3]
Hx_144_12_12, Hz_144_12_12 = generateBicycleCode(12, 6, aX_144_12_12, aY_144_12_12, bX_144_12_12, bY_144_12_12)
codes["Hx_144_12_12"] = Hx_144_12_12
codes["Hz_144_12_12"] = Hz_144_12_12
bbCodes["144_12_12"] = [Hx_144_12_12, Hz_144_12_12]

aX_288_12_18 = [3]
aY_288_12_18 = [2, 7]
bX_288_12_18 = [1, 2]
bY_288_12_18 = [3]
Hx_288_12_18, Hz_288_12_18 = generateBicycleCode(12, 12, aX_288_12_18, aY_288_12_18, bX_288_12_18, bY_288_12_18)
codes["Hx_288_12_18"] = Hx_288_12_18
codes["Hz_288_12_18"] = Hz_288_12_18
bbCodes["288_12_18"] = [Hx_288_12_18, Hz_288_12_18]

aX_360_12_24 = [9]
aY_360_12_24 = [1, 2]
bX_360_12_24 = [25, 26]
bY_360_12_24 = [3]
Hx_360_12_24, Hz_360_12_24 = generateBicycleCode(30, 6, aX_360_12_24, aY_360_12_24, bX_360_12_24, bY_360_12_24)
codes["Hx_360_12_24"] = Hx_360_12_24
codes["Hz_360_12_24"] = Hz_360_12_24
bbCodes["360_12_24"] = [Hx_360_12_24, Hz_360_12_24]


aX_756_16_34 = [3]
aY_756_16_34 = [10, 17] 
bX_756_16_34 = [3, 19]
bY_756_16_34 = [5]
Hx_756_16_34, Hz_756_16_34 = generateBicycleCode(21, 18, aX_756_16_34, aY_756_16_34, bX_756_16_34, bY_756_16_34)
codes["Hx_756_16_34"] = Hx_756_16_34
codes["Hz_756_16_34"] = Hz_756_16_34
bbCodes["756_16_34"] = [Hx_756_16_34, Hz_756_16_34]


##########   Codes from the paper Fault-Tolerant Quantum Computing with Trapped Ions: The Walking Cat Architecture https://arxiv.org/pdf/2604.19481
# Table XXX row 1: BB, w = 8, l = 16, m = 4, [[128, 14, <= 14]]
# a = 1 + y + x + x^3, b = y^3 + x^5 y^3 + x^7 y^2 + x^10
a_128_14_14_BB16x4 = [(0, 0), (0, 1), (1, 0), (3, 0)]
b_128_14_14_BB16x4 = [(0, 3), (5, 3), (7, 2), (10, 0)]
Hx_128_14_14_BB16x4, Hz_128_14_14_BB16x4 = generateBicycleCodeXY(16, 4, a_128_14_14_BB16x4, b_128_14_14_BB16x4)
codes["Hx_128_14_14_BB16x4"] = Hx_128_14_14_BB16x4
codes["Hz_128_14_14_BB16x4"] = Hz_128_14_14_BB16x4
bbCodes["128_14_14_BB16x4"] = [Hx_128_14_14_BB16x4, Hz_128_14_14_BB16x4]

# Table XXX row 2: GB, w = 8, l = 63, m = 1, [[126, 18, <= 12]]
# a = 1 + x + x^4 + x^36, b = x^5 + x^7 + x^22 + x^29
a_126_18_12_GB63 = [(0, 0), (1, 0), (4, 0), (36, 0)]
b_126_18_12_GB63 = [(5, 0), (7, 0), (22, 0), (29, 0)]
Hx_126_18_12_GB63, Hz_126_18_12_GB63 = generateBicycleCodeXY(63, 1, a_126_18_12_GB63, b_126_18_12_GB63)
codes["Hx_126_18_12_GB63"] = Hx_126_18_12_GB63
codes["Hz_126_18_12_GB63"] = Hz_126_18_12_GB63
bbCodes["126_18_12_GB63"] = [Hx_126_18_12_GB63, Hz_126_18_12_GB63]

# Table XXX row 3: GB, w = 8, l = 63, m = 1, [[126, 20, <= 11]]
# a = 1 + x + x^3 + x^41, b = x^19 + x^29 + x^52 + x^58
a_126_20_11_GB63 = [(0, 0), (1, 0), (3, 0), (41, 0)]
b_126_20_11_GB63 = [(19, 0), (29, 0), (52, 0), (58, 0)]
Hx_126_20_11_GB63, Hz_126_20_11_GB63 = generateBicycleCodeXY(63, 1, a_126_20_11_GB63, b_126_20_11_GB63)
codes["Hx_126_20_11_GB63"] = Hx_126_20_11_GB63
codes["Hz_126_20_11_GB63"] = Hz_126_20_11_GB63
bbCodes["126_20_11_GB63"] = [Hx_126_20_11_GB63, Hz_126_20_11_GB63]

# Table XXX row 4: BB, w = 8, l = 9, m = 7, [[126, 20, <= 11]]
# a = 1 + x y + x^2 y^4 + x^5 y^6, b = x + x^2 y + x^4 y^6 + x^7 y^4
a_126_20_11_BB9x7 = [(0, 0), (1, 1), (2, 4), (5, 6)]
b_126_20_11_BB9x7 = [(1, 0), (2, 1), (4, 6), (7, 4)]
Hx_126_20_11_BB9x7, Hz_126_20_11_BB9x7 = generateBicycleCodeXY(9, 7, a_126_20_11_BB9x7, b_126_20_11_BB9x7)
codes["Hx_126_20_11_BB9x7"] = Hx_126_20_11_BB9x7
codes["Hz_126_20_11_BB9x7"] = Hz_126_20_11_BB9x7
bbCodes["126_20_11_BB9x7"] = [Hx_126_20_11_BB9x7, Hz_126_20_11_BB9x7]

# Table XXX row 5: BB, w = 8, l = 12, m = 6, [[144, 14, <= 14]]
# a = 1 + y + x + x^5 y^4, b = 1 + x^2 y^3 + x^6 y^2 + x^7 y^5
a_144_14_14_BB12x6 = [(0, 0), (0, 1), (1, 0), (5, 4)]
b_144_14_14_BB12x6 = [(0, 0), (2, 3), (6, 2), (7, 5)]
Hx_144_14_14_BB12x6, Hz_144_14_14_BB12x6 = generateBicycleCodeXY(12, 6, a_144_14_14_BB12x6, b_144_14_14_BB12x6)
codes["Hx_144_14_14_BB12x6"] = Hx_144_14_14_BB12x6
codes["Hz_144_14_14_BB12x6"] = Hz_144_14_14_BB12x6
bbCodes["144_14_14_BB12x6"] = [Hx_144_14_14_BB12x6, Hz_144_14_14_BB12x6]

# Table XXX row 6: GB, w = 8, l = 62, m = 1, [[124, 12, <= 14]]
# a = 1 + x + x^4 + x^38, b = x^8 + x^18 + x^34 + x^45
a_124_12_14_GB62 = [(0, 0), (1, 0), (4, 0), (38, 0)]
b_124_12_14_GB62 = [(8, 0), (18, 0), (34, 0), (45, 0)]
Hx_124_12_14_GB62, Hz_124_12_14_GB62 = generateBicycleCodeXY(62, 1, a_124_12_14_GB62, b_124_12_14_GB62)
codes["Hx_124_12_14_GB62"] = Hx_124_12_14_GB62
codes["Hz_124_12_14_GB62"] = Hz_124_12_14_GB62
bbCodes["124_12_14_GB62"] = [Hx_124_12_14_GB62, Hz_124_12_14_GB62]

# Table XXX row 7: GB, w = 8, l = 51, m = 1, [[102, 22, 9]] (* in the paper: used elsewhere in it)
# a = x^22 + x^26 + x^37 + x^50, b = x^19 + x^28 + x^29 + x^35
a_102_22_9_GB51 = [(22, 0), (26, 0), (37, 0), (50, 0)]
b_102_22_9_GB51 = [(19, 0), (28, 0), (29, 0), (35, 0)]
Hx_102_22_9_GB51, Hz_102_22_9_GB51 = generateBicycleCodeXY(51, 1, a_102_22_9_GB51, b_102_22_9_GB51)
codes["Hx_102_22_9_GB51"] = Hx_102_22_9_GB51
codes["Hz_102_22_9_GB51"] = Hz_102_22_9_GB51
bbCodes["102_22_9_GB51"] = [Hx_102_22_9_GB51, Hz_102_22_9_GB51]

# Table XXX row 8: GB, w = 8, l = 70, m = 1, [[140, 10, 15]]
# a = 1 + x + x^4 + x^13, b = 1 + x^20 + x^24 + x^26
a_140_10_15_GB70 = [(0, 0), (1, 0), (4, 0), (13, 0)]
b_140_10_15_GB70 = [(0, 0), (20, 0), (24, 0), (26, 0)]
Hx_140_10_15_GB70, Hz_140_10_15_GB70 = generateBicycleCodeXY(70, 1, a_140_10_15_GB70, b_140_10_15_GB70)
codes["Hx_140_10_15_GB70"] = Hx_140_10_15_GB70
codes["Hz_140_10_15_GB70"] = Hz_140_10_15_GB70
bbCodes["140_10_15_GB70"] = [Hx_140_10_15_GB70, Hz_140_10_15_GB70]

# Table XXX row 9: BB, w = 8, l = 12, m = 4, [[96, 10, <= 12]]
# a = 1 + y + x + x^4, b = x^2 + x^7 y^2 + x^8 y^3 + x^10 y^3
a_96_10_12_BB12x4 = [(0, 0), (0, 1), (1, 0), (4, 0)]
b_96_10_12_BB12x4 = [(2, 0), (7, 2), (8, 3), (10, 3)]
Hx_96_10_12_BB12x4, Hz_96_10_12_BB12x4 = generateBicycleCodeXY(12, 4, a_96_10_12_BB12x4, b_96_10_12_BB12x4)
codes["Hx_96_10_12_BB12x4"] = Hx_96_10_12_BB12x4
codes["Hz_96_10_12_BB12x4"] = Hz_96_10_12_BB12x4
bbCodes["96_10_12_BB12x4"] = [Hx_96_10_12_BB12x4, Hz_96_10_12_BB12x4]

# Table XXX row 10: GB, w = 8, l = 48, m = 1, [[96, 10, <= 12]]
# a = 1 + x + x^3 + x^22, b = x^8 + x^15 + x^24 + x^35
a_96_10_12_GB48 = [(0, 0), (1, 0), (3, 0), (22, 0)]
b_96_10_12_GB48 = [(8, 0), (15, 0), (24, 0), (35, 0)]
Hx_96_10_12_GB48, Hz_96_10_12_GB48 = generateBicycleCodeXY(48, 1, a_96_10_12_GB48, b_96_10_12_GB48)
codes["Hx_96_10_12_GB48"] = Hx_96_10_12_GB48
codes["Hz_96_10_12_GB48"] = Hz_96_10_12_GB48
bbCodes["96_10_12_GB48"] = [Hx_96_10_12_GB48, Hz_96_10_12_GB48]

# Table XXX row 11: BB, w = 8, l = 12, m = 4, [[96, 22, 8]]
# a = 1 + y + x + x^7 y, b = x y + x^3 y^2 + x^3 y^3 + x^7
a_96_22_8_BB12x4 = [(0, 0), (0, 1), (1, 0), (7, 1)]
b_96_22_8_BB12x4 = [(1, 1), (3, 2), (3, 3), (7, 0)]
Hx_96_22_8_BB12x4, Hz_96_22_8_BB12x4 = generateBicycleCodeXY(12, 4, a_96_22_8_BB12x4, b_96_22_8_BB12x4)
codes["Hx_96_22_8_BB12x4"] = Hx_96_22_8_BB12x4
codes["Hz_96_22_8_BB12x4"] = Hz_96_22_8_BB12x4
bbCodes["96_22_8_BB12x4"] = [Hx_96_22_8_BB12x4, Hz_96_22_8_BB12x4]

# Table XXX row 12: GB, w = 8, l = 49, m = 1, [[98, 8, <= 13]]
# a = 1 + x + x^3 + x^41, b = x^5 + x^22 + x^32 + x^48
a_98_8_13_GB49 = [(0, 0), (1, 0), (3, 0), (41, 0)]
b_98_8_13_GB49 = [(5, 0), (22, 0), (32, 0), (48, 0)]
Hx_98_8_13_GB49, Hz_98_8_13_GB49 = generateBicycleCodeXY(49, 1, a_98_8_13_GB49, b_98_8_13_GB49)
codes["Hx_98_8_13_GB49"] = Hx_98_8_13_GB49
codes["Hz_98_8_13_GB49"] = Hz_98_8_13_GB49
bbCodes["98_8_13_GB49"] = [Hx_98_8_13_GB49, Hz_98_8_13_GB49]

# Table XXX row 13: BB, w = 8, l = 7, m = 6, [[84, 8, <= 12]]
# a = 1 + x + x^2 + x^4 y, b = y^4 + x y^5 + x^2 y^4 + x^4 y^2
a_84_8_12_BB7x6 = [(0, 0), (1, 0), (2, 0), (4, 1)]
b_84_8_12_BB7x6 = [(0, 4), (1, 5), (2, 4), (4, 2)]
Hx_84_8_12_BB7x6, Hz_84_8_12_BB7x6 = generateBicycleCodeXY(7, 6, a_84_8_12_BB7x6, b_84_8_12_BB7x6)
codes["Hx_84_8_12_BB7x6"] = Hx_84_8_12_BB7x6
codes["Hz_84_8_12_BB7x6"] = Hz_84_8_12_BB7x6
bbCodes["84_8_12_BB7x6"] = [Hx_84_8_12_BB7x6, Hz_84_8_12_BB7x6]

# Table XXX row 14: GB, w = 7, l = 63, m = 1, [[126, 12, <= 12]]
# a = 1 + x + x^8 + x^18, b = 1 + x^23 + x^28
a_126_12_12_GB63 = [(0, 0), (1, 0), (8, 0), (18, 0)]
b_126_12_12_GB63 = [(0, 0), (23, 0), (28, 0)]
Hx_126_12_12_GB63, Hz_126_12_12_GB63 = generateBicycleCodeXY(63, 1, a_126_12_12_GB63, b_126_12_12_GB63)
codes["Hx_126_12_12_GB63"] = Hx_126_12_12_GB63
codes["Hz_126_12_12_GB63"] = Hz_126_12_12_GB63
bbCodes["126_12_12_GB63"] = [Hx_126_12_12_GB63, Hz_126_12_12_GB63]

# Table XXX row 15: GB, w = 7, l = 63, m = 1, [[126, 16, <= 10]]
# a = 1 + x + x^3 + x^19, b = x^13 + x^18 + x^53
a_126_16_10_GB63 = [(0, 0), (1, 0), (3, 0), (19, 0)]
b_126_16_10_GB63 = [(13, 0), (18, 0), (53, 0)]
Hx_126_16_10_GB63, Hz_126_16_10_GB63 = generateBicycleCodeXY(63, 1, a_126_16_10_GB63, b_126_16_10_GB63)
codes["Hx_126_16_10_GB63"] = Hx_126_16_10_GB63
codes["Hz_126_16_10_GB63"] = Hz_126_16_10_GB63
bbCodes["126_16_10_GB63"] = [Hx_126_16_10_GB63, Hz_126_16_10_GB63]

# Table XXX row 16: GB, w = 8, l = 42, m = 1, [[84, 16, 8]]
# a = 1 + x + x^3 + x^8, b = 1 + x^20 + x^30 + x^34
a_84_16_8_GB42 = [(0, 0), (1, 0), (3, 0), (8, 0)]
b_84_16_8_GB42 = [(0, 0), (20, 0), (30, 0), (34, 0)]
Hx_84_16_8_GB42, Hz_84_16_8_GB42 = generateBicycleCodeXY(42, 1, a_84_16_8_GB42, b_84_16_8_GB42)
codes["Hx_84_16_8_GB42"] = Hx_84_16_8_GB42
codes["Hz_84_16_8_GB42"] = Hz_84_16_8_GB42
bbCodes["84_16_8_GB42"] = [Hx_84_16_8_GB42, Hz_84_16_8_GB42]

# Table XXX row 17: BB, w = 6, l = 12, m = 6, [[144, 12, 12]] (× in the paper: IBM code)
# a = x^3 + y + y^2, b = y^3 + x + x^2
# already generated above as Hx_144_12_12, Hz_144_12_12
bbCodes["144_12_12_BB12x6_a"] = [Hx_144_12_12, Hz_144_12_12]

# Table XXX row 18: BB, w = 6, l = 12, m = 6, [[144, 12, <= 12]]
# a = 1 + y + x^3 y^2, b = x + x^2 + x^3 y^3
a_144_12_12_BB12x6_b = [(0, 0), (0, 1), (3, 2)]
b_144_12_12_BB12x6_b = [(1, 0), (2, 0), (3, 3)]
Hx_144_12_12_BB12x6_b, Hz_144_12_12_BB12x6_b = generateBicycleCodeXY(12, 6, a_144_12_12_BB12x6_b, b_144_12_12_BB12x6_b)
codes["Hx_144_12_12_BB12x6_b"] = Hx_144_12_12_BB12x6_b
codes["Hz_144_12_12_BB12x6_b"] = Hz_144_12_12_BB12x6_b
bbCodes["144_12_12_BB12x6_b"] = [Hx_144_12_12_BB12x6_b, Hz_144_12_12_BB12x6_b]

# Table XXX row 19: GB, w = 7, l = 45, m = 1, [[90, 8, <= 11]]
# a = 1 + x + x^4 + x^40, b = x^8 + x^22 + x^34
a_90_8_11_GB45 = [(0, 0), (1, 0), (4, 0), (40, 0)]
b_90_8_11_GB45 = [(8, 0), (22, 0), (34, 0)]
Hx_90_8_11_GB45, Hz_90_8_11_GB45 = generateBicycleCodeXY(45, 1, a_90_8_11_GB45, b_90_8_11_GB45)
codes["Hx_90_8_11_GB45"] = Hx_90_8_11_GB45
codes["Hz_90_8_11_GB45"] = Hz_90_8_11_GB45
bbCodes["90_8_11_GB45"] = [Hx_90_8_11_GB45, Hz_90_8_11_GB45]

# Table XXX row 20: BB, w = 8, l = 12, m = 2, [[48, 8, 8]]
# a = 1 + y + x + x^4, b = y + x y + x^3 y + x^7
a_48_8_8_BB12x2 = [(0, 0), (0, 1), (1, 0), (4, 0)]
b_48_8_8_BB12x2 = [(0, 1), (1, 1), (3, 1), (7, 0)]
Hx_48_8_8_BB12x2, Hz_48_8_8_BB12x2 = generateBicycleCodeXY(12, 2, a_48_8_8_BB12x2, b_48_8_8_BB12x2)
codes["Hx_48_8_8_BB12x2"] = Hx_48_8_8_BB12x2
codes["Hz_48_8_8_BB12x2"] = Hz_48_8_8_BB12x2
bbCodes["48_8_8_BB12x2"] = [Hx_48_8_8_BB12x2, Hz_48_8_8_BB12x2]

# Table XXX row 21: GB, w = 7, l = 42, m = 1, [[84, 10, 9]]
# a = 1 + x + x^4 + x^9, b = x^4 + x^17 + x^36
a_84_10_9_GB42 = [(0, 0), (1, 0), (4, 0), (9, 0)]
b_84_10_9_GB42 = [(4, 0), (17, 0), (36, 0)]
Hx_84_10_9_GB42, Hz_84_10_9_GB42 = generateBicycleCodeXY(42, 1, a_84_10_9_GB42, b_84_10_9_GB42)
codes["Hx_84_10_9_GB42"] = Hx_84_10_9_GB42
codes["Hz_84_10_9_GB42"] = Hz_84_10_9_GB42
bbCodes["84_10_9_GB42"] = [Hx_84_10_9_GB42, Hz_84_10_9_GB42]

# Table XXX row 22: GB, w = 6, l = 60, m = 1, [[120, 8, <= 12]]
# a = 1 + x + x^4, b = x^22 + x^35 + x^58
a_120_8_12_GB60 = [(0, 0), (1, 0), (4, 0)]
b_120_8_12_GB60 = [(22, 0), (35, 0), (58, 0)]
Hx_120_8_12_GB60, Hz_120_8_12_GB60 = generateBicycleCodeXY(60, 1, a_120_8_12_GB60, b_120_8_12_GB60)
codes["Hx_120_8_12_GB60"] = Hx_120_8_12_GB60
codes["Hz_120_8_12_GB60"] = Hz_120_8_12_GB60
bbCodes["120_8_12_GB60"] = [Hx_120_8_12_GB60, Hz_120_8_12_GB60]

# Table XXX row 23: BB, w = 6, l = 15, m = 3, [[90, 8, 10]] (× in the paper: IBM code)
# a = x^9 + y + y^2, b = 1 + x^2 + x^7
# already generated above as Hx_90_8_10, Hz_90_8_10
bbCodes["90_8_10_BB15x3_a"] = [Hx_90_8_10, Hz_90_8_10]

# Table XXX row 24: BB, w = 6, l = 15, m = 3, [[90, 8, <= 10]]
# a = 1 + y + x^3 y^2, b = 1 + x^4 + x^14
a_90_8_10_BB15x3_b = [(0, 0), (0, 1), (3, 2)]
b_90_8_10_BB15x3_b = [(0, 0), (4, 0), (14, 0)]
Hx_90_8_10_BB15x3_b, Hz_90_8_10_BB15x3_b = generateBicycleCodeXY(15, 3, a_90_8_10_BB15x3_b, b_90_8_10_BB15x3_b)
codes["Hx_90_8_10_BB15x3_b"] = Hx_90_8_10_BB15x3_b
codes["Hz_90_8_10_BB15x3_b"] = Hz_90_8_10_BB15x3_b
bbCodes["90_8_10_BB15x3_b"] = [Hx_90_8_10_BB15x3_b, Hz_90_8_10_BB15x3_b]

# Table XXX row 25: GB, w = 6, l = 49, m = 1, [[98, 6, <= 12]]
# a = 1 + x + x^3, b = x^6 + x^18 + x^45
a_98_6_12_GB49 = [(0, 0), (1, 0), (3, 0)]
b_98_6_12_GB49 = [(6, 0), (18, 0), (45, 0)]
Hx_98_6_12_GB49, Hz_98_6_12_GB49 = generateBicycleCodeXY(49, 1, a_98_6_12_GB49, b_98_6_12_GB49)
codes["Hx_98_6_12_GB49"] = Hx_98_6_12_GB49
codes["Hz_98_6_12_GB49"] = Hz_98_6_12_GB49
bbCodes["98_6_12_GB49"] = [Hx_98_6_12_GB49, Hz_98_6_12_GB49]

# Table XXX row 26: GB, w = 8, l = 18, m = 1, [[36, 8, 6]]
# a = 1 + x + x^3 + x^10, b = 1 + x^13 + x^15 + x^16
a_36_8_6_GB18 = [(0, 0), (1, 0), (3, 0), (10, 0)]
b_36_8_6_GB18 = [(0, 0), (13, 0), (15, 0), (16, 0)]
Hx_36_8_6_GB18, Hz_36_8_6_GB18 = generateBicycleCodeXY(18, 1, a_36_8_6_GB18, b_36_8_6_GB18)
codes["Hx_36_8_6_GB18"] = Hx_36_8_6_GB18
codes["Hz_36_8_6_GB18"] = Hz_36_8_6_GB18
bbCodes["36_8_6_GB18"] = [Hx_36_8_6_GB18, Hz_36_8_6_GB18]

# Table XXX row 27: GB, w = 8, l = 24, m = 1, [[48, 6, 8]]
# a = 1 + x + x^3 + x^6, b = x^7 + x^14 + x^16 + x^17
a_48_6_8_GB24 = [(0, 0), (1, 0), (3, 0), (6, 0)]
b_48_6_8_GB24 = [(7, 0), (14, 0), (16, 0), (17, 0)]
Hx_48_6_8_GB24, Hz_48_6_8_GB24 = generateBicycleCodeXY(24, 1, a_48_6_8_GB24, b_48_6_8_GB24)
codes["Hx_48_6_8_GB24"] = Hx_48_6_8_GB24
codes["Hz_48_6_8_GB24"] = Hz_48_6_8_GB24
bbCodes["48_6_8_GB24"] = [Hx_48_6_8_GB24, Hz_48_6_8_GB24]

# Table XXX row 28: BB, w = 8, l = 8, m = 3, [[48, 6, 8]]
# a = 1 + x + x^2 y + x^3 y^2, b = y^2 + x y + x^3 + x^6
a_48_6_8_BB8x3 = [(0, 0), (1, 0), (2, 1), (3, 2)]
b_48_6_8_BB8x3 = [(0, 2), (1, 1), (3, 0), (6, 0)]
Hx_48_6_8_BB8x3, Hz_48_6_8_BB8x3 = generateBicycleCodeXY(8, 3, a_48_6_8_BB8x3, b_48_6_8_BB8x3)
codes["Hx_48_6_8_BB8x3"] = Hx_48_6_8_BB8x3
codes["Hz_48_6_8_BB8x3"] = Hz_48_6_8_BB8x3
bbCodes["48_6_8_BB8x3"] = [Hx_48_6_8_BB8x3, Hz_48_6_8_BB8x3]

# Table XXX row 29: GB, w = 7, l = 31, m = 1, [[62, 10, 7]]
# a = 1 + x + x^3 + x^27, b = 1 + x^17 + x^30
a_62_10_7_GB31 = [(0, 0), (1, 0), (3, 0), (27, 0)]
b_62_10_7_GB31 = [(0, 0), (17, 0), (30, 0)]
Hx_62_10_7_GB31, Hz_62_10_7_GB31 = generateBicycleCodeXY(31, 1, a_62_10_7_GB31, b_62_10_7_GB31)
codes["Hx_62_10_7_GB31"] = Hx_62_10_7_GB31
codes["Hz_62_10_7_GB31"] = Hz_62_10_7_GB31
bbCodes["62_10_7_GB31"] = [Hx_62_10_7_GB31, Hz_62_10_7_GB31]

# Table XXX row 30: BB, w = 6, l = 12, m = 3, [[72, 8, 8]]
# a = 1 + y + x^3 y^2, b = y^2 + x + x^8 y
a_72_8_8_BB12x3 = [(0, 0), (0, 1), (3, 2)]
b_72_8_8_BB12x3 = [(0, 2), (1, 0), (8, 1)]
Hx_72_8_8_BB12x3, Hz_72_8_8_BB12x3 = generateBicycleCodeXY(12, 3, a_72_8_8_BB12x3, b_72_8_8_BB12x3)
codes["Hx_72_8_8_BB12x3"] = Hx_72_8_8_BB12x3
codes["Hz_72_8_8_BB12x3"] = Hz_72_8_8_BB12x3
bbCodes["72_8_8_BB12x3"] = [Hx_72_8_8_BB12x3, Hz_72_8_8_BB12x3]

# Table XXX row 31: GB, w = 7, l = 21, m = 1, [[42, 6, 7]]
# a = 1 + x + x^2 + x^5, b = 1 + x + x^10
a_42_6_7_GB21 = [(0, 0), (1, 0), (2, 0), (5, 0)]
b_42_6_7_GB21 = [(0, 0), (1, 0), (10, 0)]
Hx_42_6_7_GB21, Hz_42_6_7_GB21 = generateBicycleCodeXY(21, 1, a_42_6_7_GB21, b_42_6_7_GB21)
codes["Hx_42_6_7_GB21"] = Hx_42_6_7_GB21
codes["Hz_42_6_7_GB21"] = Hz_42_6_7_GB21
bbCodes["42_6_7_GB21"] = [Hx_42_6_7_GB21, Hz_42_6_7_GB21]

# Table XXX row 32: BB, w = 7, l = 7, m = 5, [[70, 6, 9]] (* in the paper: used elsewhere in it)
# a = y^2 + x^2 + x^3 + x^4, b = y + x + x^3
a_70_6_9_BB7x5_a = [(0, 2), (2, 0), (3, 0), (4, 0)]
b_70_6_9_BB7x5_a = [(0, 1), (1, 0), (3, 0)]
Hx_70_6_9_BB7x5_a, Hz_70_6_9_BB7x5_a = generateBicycleCodeXY(7, 5, a_70_6_9_BB7x5_a, b_70_6_9_BB7x5_a)
codes["Hx_70_6_9_BB7x5_a"] = Hx_70_6_9_BB7x5_a
codes["Hz_70_6_9_BB7x5_a"] = Hz_70_6_9_BB7x5_a
bbCodes["70_6_9_BB7x5_a"] = [Hx_70_6_9_BB7x5_a, Hz_70_6_9_BB7x5_a]

# Table XXX row 33: BB, w = 7, l = 7, m = 5, [[70, 6, 9]]
# a = y^3 + x y + x^2 y^2 + x^5, b = x y^3 + x^5 + x^6 y^2
a_70_6_9_BB7x5_b = [(0, 3), (1, 1), (2, 2), (5, 0)]
b_70_6_9_BB7x5_b = [(1, 3), (5, 0), (6, 2)]
Hx_70_6_9_BB7x5_b, Hz_70_6_9_BB7x5_b = generateBicycleCodeXY(7, 5, a_70_6_9_BB7x5_b, b_70_6_9_BB7x5_b)
codes["Hx_70_6_9_BB7x5_b"] = Hx_70_6_9_BB7x5_b
codes["Hz_70_6_9_BB7x5_b"] = Hz_70_6_9_BB7x5_b
bbCodes["70_6_9_BB7x5_b"] = [Hx_70_6_9_BB7x5_b, Hz_70_6_9_BB7x5_b]

# Table XXX row 34: GB, w = 6, l = 28, m = 1, [[56, 6, 8]]
# a = 1 + x + x^5, b = 1 + x^12 + x^22
a_56_6_8_GB28 = [(0, 0), (1, 0), (5, 0)]
b_56_6_8_GB28 = [(0, 0), (12, 0), (22, 0)]
Hx_56_6_8_GB28, Hz_56_6_8_GB28 = generateBicycleCodeXY(28, 1, a_56_6_8_GB28, b_56_6_8_GB28)
codes["Hx_56_6_8_GB28"] = Hx_56_6_8_GB28
codes["Hz_56_6_8_GB28"] = Hz_56_6_8_GB28
bbCodes["56_6_8_GB28"] = [Hx_56_6_8_GB28, Hz_56_6_8_GB28]

# Table XXX row 35: BB, w = 6, l = 6, m = 6, [[72, 12, 6]] (× in the paper: IBM code)
# a = x^3 + y + y^2, b = y^3 + x + x^2
# already generated above as H_x_72_12_6, H_z_72_12_6
bbCodes["72_12_6_BB6x6_a"] = [H_x_72_12_6, H_z_72_12_6]

# Table XXX row 36: BB, w = 6, l = 6, m = 6, [[72, 12, 6]]
# a = 1 + y + x^3 y^2, b = 1 + x + x^2 y^3
a_72_12_6_BB6x6_b = [(0, 0), (0, 1), (3, 2)]
b_72_12_6_BB6x6_b = [(0, 0), (1, 0), (2, 3)]
Hx_72_12_6_BB6x6_b, Hz_72_12_6_BB6x6_b = generateBicycleCodeXY(6, 6, a_72_12_6_BB6x6_b, b_72_12_6_BB6x6_b)
codes["Hx_72_12_6_BB6x6_b"] = Hx_72_12_6_BB6x6_b
codes["Hz_72_12_6_BB6x6_b"] = Hz_72_12_6_BB6x6_b
bbCodes["72_12_6_BB6x6_b"] = [Hx_72_12_6_BB6x6_b, Hz_72_12_6_BB6x6_b]

# Table XXX row 37: GB, w = 7, l = 21, m = 1, [[42, 10, 5]]
# a = 1 + x + x^3 + x^13, b = x^3 + x^19 + x^20
a_42_10_5_GB21 = [(0, 0), (1, 0), (3, 0), (13, 0)]
b_42_10_5_GB21 = [(3, 0), (19, 0), (20, 0)]
Hx_42_10_5_GB21, Hz_42_10_5_GB21 = generateBicycleCodeXY(21, 1, a_42_10_5_GB21, b_42_10_5_GB21)
codes["Hx_42_10_5_GB21"] = Hx_42_10_5_GB21
codes["Hz_42_10_5_GB21"] = Hz_42_10_5_GB21
bbCodes["42_10_5_GB21"] = [Hx_42_10_5_GB21, Hz_42_10_5_GB21]

# Table XXX row 38: GB, w = 8, l = 22, m = 1, [[44, 4, 8]]
# a = 1 + x + x^3 + x^12, b = 1 + x^4 + x^9 + x^15
a_44_4_8_GB22 = [(0, 0), (1, 0), (3, 0), (12, 0)]
b_44_4_8_GB22 = [(0, 0), (4, 0), (9, 0), (15, 0)]
Hx_44_4_8_GB22, Hz_44_4_8_GB22 = generateBicycleCodeXY(22, 1, a_44_4_8_GB22, b_44_4_8_GB22)
codes["Hx_44_4_8_GB22"] = Hx_44_4_8_GB22
codes["Hz_44_4_8_GB22"] = Hz_44_4_8_GB22
bbCodes["44_4_8_GB22"] = [Hx_44_4_8_GB22, Hz_44_4_8_GB22]

# Table XXX row 39: BB, w = 8, l = 11, m = 2, [[44, 4, 8]]
# a = 1 + x + x^2 + x^4, b = y + x y + x^3 + x^7
a_44_4_8_BB11x2 = [(0, 0), (1, 0), (2, 0), (4, 0)]
b_44_4_8_BB11x2 = [(0, 1), (1, 1), (3, 0), (7, 0)]
Hx_44_4_8_BB11x2, Hz_44_4_8_BB11x2 = generateBicycleCodeXY(11, 2, a_44_4_8_BB11x2, b_44_4_8_BB11x2)
codes["Hx_44_4_8_BB11x2"] = Hx_44_4_8_BB11x2
codes["Hz_44_4_8_BB11x2"] = Hz_44_4_8_BB11x2
bbCodes["44_4_8_BB11x2"] = [Hx_44_4_8_BB11x2, Hz_44_4_8_BB11x2]

# Table XXX row 40: GB, w = 6, l = 31, m = 1, [[62, 10, 6]]
# a = 1 + x + x^12, b = 1 + x^3 + x^8
a_62_10_6_GB31 = [(0, 0), (1, 0), (12, 0)]
b_62_10_6_GB31 = [(0, 0), (3, 0), (8, 0)]
Hx_62_10_6_GB31, Hz_62_10_6_GB31 = generateBicycleCodeXY(31, 1, a_62_10_6_GB31, b_62_10_6_GB31)
codes["Hx_62_10_6_GB31"] = Hx_62_10_6_GB31
codes["Hz_62_10_6_GB31"] = Hz_62_10_6_GB31
bbCodes["62_10_6_GB31"] = [Hx_62_10_6_GB31, Hz_62_10_6_GB31]

# Table XXX row 41: BB, w = 6, l = 8, m = 3, [[48, 4, 8]]
# a = 1 + y + x^2 y^2, b = x + x^4 y^2 + x^5 y
a_48_4_8_BB8x3 = [(0, 0), (0, 1), (2, 2)]
b_48_4_8_BB8x3 = [(1, 0), (4, 2), (5, 1)]
Hx_48_4_8_BB8x3, Hz_48_4_8_BB8x3 = generateBicycleCodeXY(8, 3, a_48_4_8_BB8x3, b_48_4_8_BB8x3)
codes["Hx_48_4_8_BB8x3"] = Hx_48_4_8_BB8x3
codes["Hz_48_4_8_BB8x3"] = Hz_48_4_8_BB8x3
bbCodes["48_4_8_BB8x3"] = [Hx_48_4_8_BB8x3, Hz_48_4_8_BB8x3]

# Table XXX row 42: GB, w = 6, l = 24, m = 1, [[48, 4, 8]]
# a = 1 + x + x^8, b = x^2 + x^19 + x^21
a_48_4_8_GB24_a = [(0, 0), (1, 0), (8, 0)]
b_48_4_8_GB24_a = [(2, 0), (19, 0), (21, 0)]
Hx_48_4_8_GB24_a, Hz_48_4_8_GB24_a = generateBicycleCodeXY(24, 1, a_48_4_8_GB24_a, b_48_4_8_GB24_a)
codes["Hx_48_4_8_GB24_a"] = Hx_48_4_8_GB24_a
codes["Hz_48_4_8_GB24_a"] = Hz_48_4_8_GB24_a
bbCodes["48_4_8_GB24_a"] = [Hx_48_4_8_GB24_a, Hz_48_4_8_GB24_a]

# Table XXX row 43: GB, w = 7, l = 24, m = 1, [[48, 4, 8]]
# a = 1 + x + x^3 + x^19, b = x^9 + x^11 + x^16
a_48_4_8_GB24_b = [(0, 0), (1, 0), (3, 0), (19, 0)]
b_48_4_8_GB24_b = [(9, 0), (11, 0), (16, 0)]
Hx_48_4_8_GB24_b, Hz_48_4_8_GB24_b = generateBicycleCodeXY(24, 1, a_48_4_8_GB24_b, b_48_4_8_GB24_b)
codes["Hx_48_4_8_GB24_b"] = Hx_48_4_8_GB24_b
codes["Hz_48_4_8_GB24_b"] = Hz_48_4_8_GB24_b
bbCodes["48_4_8_GB24_b"] = [Hx_48_4_8_GB24_b, Hz_48_4_8_GB24_b]

# Table XXX row 44: BB, w = 6, l = 7, m = 3, [[42, 6, 6]]
# a = 1 + x + x^3 y, b = x + x^5 y^2 + x^6 y
a_42_6_6_BB7x3 = [(0, 0), (1, 0), (3, 1)]
b_42_6_6_BB7x3 = [(1, 0), (5, 2), (6, 1)]
Hx_42_6_6_BB7x3, Hz_42_6_6_BB7x3 = generateBicycleCodeXY(7, 3, a_42_6_6_BB7x3, b_42_6_6_BB7x3)
codes["Hx_42_6_6_BB7x3"] = Hx_42_6_6_BB7x3
codes["Hz_42_6_6_BB7x3"] = Hz_42_6_6_BB7x3
bbCodes["42_6_6_BB7x3"] = [Hx_42_6_6_BB7x3, Hz_42_6_6_BB7x3]

# Table XXX row 45: GB, w = 6, l = 21, m = 1, [[42, 6, 6]]
# a = 1 + x + x^3, b = x + x^12 + x^20
a_42_6_6_GB21 = [(0, 0), (1, 0), (3, 0)]
b_42_6_6_GB21 = [(1, 0), (12, 0), (20, 0)]
Hx_42_6_6_GB21, Hz_42_6_6_GB21 = generateBicycleCodeXY(21, 1, a_42_6_6_GB21, b_42_6_6_GB21)
codes["Hx_42_6_6_GB21"] = Hx_42_6_6_GB21
codes["Hz_42_6_6_GB21"] = Hz_42_6_6_GB21
bbCodes["42_6_6_GB21"] = [Hx_42_6_6_GB21, Hz_42_6_6_GB21]

# Table XXX row 46: BB, w = 6, l = 5, m = 3, [[30, 8, 4]]
# a = 1 + x + x^3 y, b = y + x y^2 + x^4 y^2
a_30_8_4_BB5x3 = [(0, 0), (1, 0), (3, 1)]
b_30_8_4_BB5x3 = [(0, 1), (1, 2), (4, 2)]
Hx_30_8_4_BB5x3, Hz_30_8_4_BB5x3 = generateBicycleCodeXY(5, 3, a_30_8_4_BB5x3, b_30_8_4_BB5x3)
codes["Hx_30_8_4_BB5x3"] = Hx_30_8_4_BB5x3
codes["Hz_30_8_4_BB5x3"] = Hz_30_8_4_BB5x3
bbCodes["30_8_4_BB5x3"] = [Hx_30_8_4_BB5x3, Hz_30_8_4_BB5x3]

# Table XXX row 47: GB, w = 6, l = 15, m = 1, [[30, 8, 4]]
# a = 1 + x + x^4, b = x^2 + x^9 + x^11
a_30_8_4_GB15 = [(0, 0), (1, 0), (4, 0)]
b_30_8_4_GB15 = [(2, 0), (9, 0), (11, 0)]
Hx_30_8_4_GB15, Hz_30_8_4_GB15 = generateBicycleCodeXY(15, 1, a_30_8_4_GB15, b_30_8_4_GB15)
codes["Hx_30_8_4_GB15"] = Hx_30_8_4_GB15
codes["Hz_30_8_4_GB15"] = Hz_30_8_4_GB15
bbCodes["30_8_4_GB15"] = [Hx_30_8_4_GB15, Hz_30_8_4_GB15]

# Table XXX row 48: BB, w = 5, l = 15, m = 2, [[60, 4, 8]]
# a = 1 + x + x^5, b = x^4 + x^10 y
a_60_4_8_BB15x2 = [(0, 0), (1, 0), (5, 0)]
b_60_4_8_BB15x2 = [(4, 0), (10, 1)]
Hx_60_4_8_BB15x2, Hz_60_4_8_BB15x2 = generateBicycleCodeXY(15, 2, a_60_4_8_BB15x2, b_60_4_8_BB15x2)
codes["Hx_60_4_8_BB15x2"] = Hx_60_4_8_BB15x2
codes["Hz_60_4_8_BB15x2"] = Hz_60_4_8_BB15x2
bbCodes["60_4_8_BB15x2"] = [Hx_60_4_8_BB15x2, Hz_60_4_8_BB15x2]

# Table XXX row 49: GB, w = 5, l = 30, m = 1, [[60, 4, 8]]
# a = 1 + x^2 + x^10, b = x^17 + x^20
a_60_4_8_GB30 = [(0, 0), (2, 0), (10, 0)]
b_60_4_8_GB30 = [(17, 0), (20, 0)]
Hx_60_4_8_GB30, Hz_60_4_8_GB30 = generateBicycleCodeXY(30, 1, a_60_4_8_GB30, b_60_4_8_GB30)
codes["Hx_60_4_8_GB30"] = Hx_60_4_8_GB30
codes["Hz_60_4_8_GB30"] = Hz_60_4_8_GB30
bbCodes["60_4_8_GB30"] = [Hx_60_4_8_GB30, Hz_60_4_8_GB30]

# Table XXX row 50: BB, w = 5, l = 8, m = 3, [[48, 4, 7]]
# a = 1 + y + x y^2, b = x^3 y^2 + x^6 y^2
a_48_4_7_BB8x3 = [(0, 0), (0, 1), (1, 2)]
b_48_4_7_BB8x3 = [(3, 2), (6, 2)]
Hx_48_4_7_BB8x3, Hz_48_4_7_BB8x3 = generateBicycleCodeXY(8, 3, a_48_4_7_BB8x3, b_48_4_7_BB8x3)
codes["Hx_48_4_7_BB8x3"] = Hx_48_4_7_BB8x3
codes["Hz_48_4_7_BB8x3"] = Hz_48_4_7_BB8x3
bbCodes["48_4_7_BB8x3"] = [Hx_48_4_7_BB8x3, Hz_48_4_7_BB8x3]

# Table XXX row 51: GB, w = 5, l = 24, m = 1, [[48, 4, 7]]
# a = 1 + x + x^8, b = x^2 + x^23
a_48_4_7_GB24 = [(0, 0), (1, 0), (8, 0)]
b_48_4_7_GB24 = [(2, 0), (23, 0)]
Hx_48_4_7_GB24, Hz_48_4_7_GB24 = generateBicycleCodeXY(24, 1, a_48_4_7_GB24, b_48_4_7_GB24)
codes["Hx_48_4_7_GB24"] = Hx_48_4_7_GB24
codes["Hz_48_4_7_GB24"] = Hz_48_4_7_GB24
bbCodes["48_4_7_GB24"] = [Hx_48_4_7_GB24, Hz_48_4_7_GB24]

# Table XXX row 52: BB, w = 5, l = 6, m = 3, [[36, 4, 6]]
# a = 1 + y + x^2, b = y^2 + x y
a_36_4_6_BB6x3 = [(0, 0), (0, 1), (2, 0)]
b_36_4_6_BB6x3 = [(0, 2), (1, 1)]
Hx_36_4_6_BB6x3, Hz_36_4_6_BB6x3 = generateBicycleCodeXY(6, 3, a_36_4_6_BB6x3, b_36_4_6_BB6x3)
codes["Hx_36_4_6_BB6x3"] = Hx_36_4_6_BB6x3
codes["Hz_36_4_6_BB6x3"] = Hz_36_4_6_BB6x3
bbCodes["36_4_6_BB6x3"] = [Hx_36_4_6_BB6x3, Hz_36_4_6_BB6x3]

# Table XXX row 53: BB, w = 7, l = 7, m = 5, [[70, 30, 3]]
# a = 1 + x + x^2 + x^5, b = 1 + x^4 + x^5
a_70_30_3_BB7x5 = [(0, 0), (1, 0), (2, 0), (5, 0)]
b_70_30_3_BB7x5 = [(0, 0), (4, 0), (5, 0)]
Hx_70_30_3_BB7x5, Hz_70_30_3_BB7x5 = generateBicycleCodeXY(7, 5, a_70_30_3_BB7x5, b_70_30_3_BB7x5)
codes["Hx_70_30_3_BB7x5"] = Hx_70_30_3_BB7x5
codes["Hz_70_30_3_BB7x5"] = Hz_70_30_3_BB7x5
bbCodes["70_30_3_BB7x5"] = [Hx_70_30_3_BB7x5, Hz_70_30_3_BB7x5]

# Table XXX row 54: GB, w = 8, l = 27, m = 1, [[54, 2, 10]] (* in the paper: used elsewhere in it)
# a = x^8 + x^13 + x^15 + x^16, b = x^7 + x^8 + x^10 + x^15
a_54_2_10_GB27 = [(8, 0), (13, 0), (15, 0), (16, 0)]
b_54_2_10_GB27 = [(7, 0), (8, 0), (10, 0), (15, 0)]
Hx_54_2_10_GB27, Hz_54_2_10_GB27 = generateBicycleCodeXY(27, 1, a_54_2_10_GB27, b_54_2_10_GB27)
codes["Hx_54_2_10_GB27"] = Hx_54_2_10_GB27
codes["Hz_54_2_10_GB27"] = Hz_54_2_10_GB27
bbCodes["54_2_10_GB27"] = [Hx_54_2_10_GB27, Hz_54_2_10_GB27]

# Table XXX row 55: GB, w = 5, l = 15, m = 1, [[30, 4, 5]]
# a = 1 + x + x^5, b = x + x^4
a_30_4_5_GB15 = [(0, 0), (1, 0), (5, 0)]
b_30_4_5_GB15 = [(1, 0), (4, 0)]
Hx_30_4_5_GB15, Hz_30_4_5_GB15 = generateBicycleCodeXY(15, 1, a_30_4_5_GB15, b_30_4_5_GB15)
codes["Hx_30_4_5_GB15"] = Hx_30_4_5_GB15
codes["Hz_30_4_5_GB15"] = Hz_30_4_5_GB15
bbCodes["30_4_5_GB15"] = [Hx_30_4_5_GB15, Hz_30_4_5_GB15]

# Table XXX row 56: GB, w = 5, l = 45, m = 1, [[90, 12, 5]]
# a = 1 + x^3 + x^15, b = x^30 + x^39
a_90_12_5_GB45 = [(0, 0), (3, 0), (15, 0)]
b_90_12_5_GB45 = [(30, 0), (39, 0)]
Hx_90_12_5_GB45, Hz_90_12_5_GB45 = generateBicycleCodeXY(45, 1, a_90_12_5_GB45, b_90_12_5_GB45)
codes["Hx_90_12_5_GB45"] = Hx_90_12_5_GB45
codes["Hz_90_12_5_GB45"] = Hz_90_12_5_GB45
bbCodes["90_12_5_GB45"] = [Hx_90_12_5_GB45, Hz_90_12_5_GB45]

# Table XXX row 57: GB, w = 5, l = 60, m = 1, [[120, 16, 5]]
# a = 1 + x^4 + x^20, b = x^18 + x^30
a_120_16_5_GB60 = [(0, 0), (4, 0), (20, 0)]
b_120_16_5_GB60 = [(18, 0), (30, 0)]
Hx_120_16_5_GB60, Hz_120_16_5_GB60 = generateBicycleCodeXY(60, 1, a_120_16_5_GB60, b_120_16_5_GB60)
codes["Hx_120_16_5_GB60"] = Hx_120_16_5_GB60
codes["Hz_120_16_5_GB60"] = Hz_120_16_5_GB60
bbCodes["120_16_5_GB60"] = [Hx_120_16_5_GB60, Hz_120_16_5_GB60]

# Table XXX row 58: BB, w = 5, l = 6, m = 4, [[48, 8, 4]]
# a = 1 + x^2 + x^4 y^2, b = x y + x^4 y^2
a_48_8_4_BB6x4 = [(0, 0), (2, 0), (4, 2)]
b_48_8_4_BB6x4 = [(1, 1), (4, 2)]
Hx_48_8_4_BB6x4, Hz_48_8_4_BB6x4 = generateBicycleCodeXY(6, 4, a_48_8_4_BB6x4, b_48_8_4_BB6x4)
codes["Hx_48_8_4_BB6x4"] = Hx_48_8_4_BB6x4
codes["Hz_48_8_4_BB6x4"] = Hz_48_8_4_BB6x4
bbCodes["48_8_4_BB6x4"] = [Hx_48_8_4_BB6x4, Hz_48_8_4_BB6x4]

# Table XXX row 59: GB, w = 5, l = 24, m = 1, [[48, 8, 4]]
# a = 1 + x^2 + x^10, b = 1 + x^18
a_48_8_4_GB24 = [(0, 0), (2, 0), (10, 0)]
b_48_8_4_GB24 = [(0, 0), (18, 0)]
Hx_48_8_4_GB24, Hz_48_8_4_GB24 = generateBicycleCodeXY(24, 1, a_48_8_4_GB24, b_48_8_4_GB24)
codes["Hx_48_8_4_GB24"] = Hx_48_8_4_GB24
codes["Hz_48_8_4_GB24"] = Hz_48_8_4_GB24
bbCodes["48_8_4_GB24"] = [Hx_48_8_4_GB24, Hz_48_8_4_GB24]

# Table XXX row 60: BB, w = 5, l = 12, m = 6, [[144, 24, 4]]
# a = 1 + y^2 + x^3 y, b = x^3 y^3 + x^6
a_144_24_4_BB12x6 = [(0, 0), (0, 2), (3, 1)]
b_144_24_4_BB12x6 = [(3, 3), (6, 0)]
Hx_144_24_4_BB12x6, Hz_144_24_4_BB12x6 = generateBicycleCodeXY(12, 6, a_144_24_4_BB12x6, b_144_24_4_BB12x6)
codes["Hx_144_24_4_BB12x6"] = Hx_144_24_4_BB12x6
codes["Hz_144_24_4_BB12x6"] = Hz_144_24_4_BB12x6
bbCodes["144_24_4_BB12x6"] = [Hx_144_24_4_BB12x6, Hz_144_24_4_BB12x6]

# Table XXX row 61: GB, w = 5, l = 72, m = 1, [[144, 24, 4]]
# a = 1 + x^12 + x^24, b = x^30 + x^48
a_144_24_4_GB72 = [(0, 0), (12, 0), (24, 0)]
b_144_24_4_GB72 = [(30, 0), (48, 0)]
Hx_144_24_4_GB72, Hz_144_24_4_GB72 = generateBicycleCodeXY(72, 1, a_144_24_4_GB72, b_144_24_4_GB72)
codes["Hx_144_24_4_GB72"] = Hx_144_24_4_GB72
codes["Hz_144_24_4_GB72"] = Hz_144_24_4_GB72
bbCodes["144_24_4_GB72"] = [Hx_144_24_4_GB72, Hz_144_24_4_GB72]
