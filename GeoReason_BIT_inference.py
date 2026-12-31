# %% Cell 2
import numpy as np, io, subprocess, zlib, struct, json, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
# Exact compressed byte offsets and checksums for this dataset revision
url='https://huggingface.co/datasets/lcybuaa/LEVIR-MCI/resolve/main/LEVIR-MCI-dataset.zip'
index={'train': [[['A_train_000001.png', 529466049, 158681, 2205403066, 8], ['A_train_000002.png', 529624809, 147998, 3308839955, 8], ['A_train_000003.png', 529772886, 139847, 4111728176, 8], ['A_train_000004.png', 529912812, 144439, 3368680790, 8], ['A_train_000005.png', 530057330, 152849, 1250837185, 8], ['A_train_000006.png', 530210258, 137527, 258819561, 8], ['A_train_000007.png', 530347864, 121552, 3520381768, 8], ['A_train_000008.png', 530469495, 146680, 1344108414, 8], ['A_train_000010.png', 530616254, 147461, 333722886, 8], ['A_train_000011.png', 530763794, 135547, 2087294097, 8], ['A_train_000012.png', 530899420, 144425, 3412056038, 8], ['A_train_000013.png', 531043924, 153469, 393160841, 8], ['A_train_000014.png', 531197472, 128140, 2839176708, 8], ['A_train_000015.png', 531325691, 120156, 2814934557, 8], ['A_train_000016.png', 531445926, 128344, 3917443893, 8], ['A_train_000017.png', 531574349, 143000, 1221048796, 8], ['A_train_000018.png', 531717428, 159264, 2745620055, 8], ['A_train_000019.png', 531876771, 163808, 3055943303, 8], ['A_train_000020.png', 532040658, 163730, 695806552, 8], ['A_train_000021.png', 532204467, 152914, 1833842184, 8], ['A_train_000022.png', 532357460, 152353, 1764924891, 8], ['A_train_000023.png', 532509892, 153893, 1001042789, 8], ['A_train_000024.png', 532663864, 159465, 265443759, 8], ['A_train_000025.png', 532823408, 152391, 2313571642, 8], ['A_train_000026.png', 532975878, 144264, 1169869318, 8], ['A_train_000027.png', 533120221, 151151, 204008534, 8], ['A_train_000028.png', 533271451, 157586, 1700230258, 8], ['A_train_000029.png', 533429116, 148593, 4087248060, 8], ['A_train_000030.png', 533577788, 149965, 1195921046, 8], ['A_train_000031.png', 533727832, 154942, 695711614, 8], ['A_train_000032.png', 533882853, 149089, 3831057883, 8], ['A_train_000033.png', 534032021, 164975, 1803176140, 8], ['A_train_000034.png', 534197075, 163107, 482618683, 8], ['A_train_000035.png', 534360261, 166486, 4269945234, 8], ['A_train_000037.png', 534526826, 160860, 741993367, 8], ['A_train_000038.png', 534687765, 163078, 2285881156, 8], ['A_train_000039.png', 534850922, 160884, 4032656118, 8], ['A_train_000040.png', 535011885, 152808, 925282694, 8], ['A_train_000041.png', 535164772, 161850, 1759926658, 8], ['A_train_000042.png', 535326701, 159591, 1899420833, 8], ['A_train_000043.png', 535486371, 156353, 640244514, 8], ['A_train_000044.png', 535642803, 156517, 954926146, 8], ['A_train_000045.png', 535799399, 150728, 3238938066, 8], ['A_train_000046.png', 535950206, 153185, 1187068498, 8], ['A_train_000047.png', 536103470, 155173, 2242888155, 8], ['A_train_000048.png', 536258722, 157530, 2315352553, 8], ['A_train_000049.png', 536416331, 147568, 4237288395, 8], ['A_train_000050.png', 536563978, 108906, 2682022561, 8]], [['B_train_000001.png', 1497613902, 151873, 1405978713, 8], ['B_train_000002.png', 1497765854, 146646, 2662246258, 8], ['B_train_000003.png', 1497912579, 135971, 787089966, 8], ['B_train_000004.png', 1498048629, 121797, 286211694, 8], ['B_train_000005.png', 1498170505, 146410, 1035158597, 8], ['B_train_000006.png', 1498316994, 134330, 2428164224, 8], ['B_train_000007.png', 1498451403, 115138, 2973328777, 8], ['B_train_000008.png', 1498566620, 143969, 771144320, 8], ['B_train_000010.png', 1498710668, 145791, 3846224113, 8], ['B_train_000011.png', 1498856538, 128402, 156598116, 8], ['B_train_000012.png', 1498985019, 143385, 1577403966, 8], ['B_train_000013.png', 1499128483, 158493, 2554525849, 8], ['B_train_000014.png', 1499287055, 155364, 1844912589, 8], ['B_train_000015.png', 1499442498, 143953, 1993976752, 8], ['B_train_000016.png', 1499586530, 136933, 3573800183, 8], ['B_train_000017.png', 1499723542, 143262, 3503892354, 8], ['B_train_000018.png', 1499866883, 149906, 2240028256, 8], ['B_train_000019.png', 1500016868, 152573, 3799670007, 8], ['B_train_000020.png', 1500169520, 147630, 1948061547, 8], ['B_train_000021.png', 1500317229, 146514, 1503922449, 8], ['B_train_000022.png', 1500463822, 147233, 3014423153, 8], ['B_train_000023.png', 1500611134, 149382, 3958756725, 8], ['B_train_000024.png', 1500760595, 153709, 3269399167, 8], ['B_train_000025.png', 1500914383, 149009, 1049075271, 8], ['B_train_000026.png', 1501063471, 149917, 1616317285, 8], ['B_train_000027.png', 1501213467, 150987, 1112383565, 8], ['B_train_000028.png', 1501364533, 150096, 2314188732, 8], ['B_train_000029.png', 1501514708, 150467, 3210143389, 8], ['B_train_000030.png', 1501665254, 141946, 1677748814, 8], ['B_train_000031.png', 1501807279, 150094, 3522036949, 8], ['B_train_000032.png', 1501957452, 142590, 1955957510, 8], ['B_train_000033.png', 1502100121, 150419, 4003903902, 8], ['B_train_000034.png', 1502250619, 145580, 2694951106, 8], ['B_train_000035.png', 1502396278, 146157, 444899795, 8], ['B_train_000037.png', 1502542514, 152507, 3098021191, 8], ['B_train_000038.png', 1502695100, 146088, 2921683872, 8], ['B_train_000039.png', 1502841267, 146968, 1801080828, 8], ['B_train_000040.png', 1502988314, 128462, 3127008085, 8], ['B_train_000041.png', 1503116855, 153936, 776778225, 8], ['B_train_000042.png', 1503270870, 149832, 189416080, 8], ['B_train_000043.png', 1503420781, 151168, 3969147550, 8], ['B_train_000044.png', 1503572028, 146448, 2888507601, 8], ['B_train_000045.png', 1503718555, 145049, 2263586213, 8], ['B_train_000046.png', 1503863683, 145153, 531204760, 8], ['B_train_000047.png', 1504008915, 158064, 2611897187, 8], ['B_train_000048.png', 1504167058, 152564, 4157863819, 8], ['B_train_000049.png', 1504319701, 147823, 3322050822, 8], ['B_train_000050.png', 1504467603, 146203, 545501062, 8]], [['label_train_000001.png', 2390080310, 100, 2999550460, 8], ['label_train_000002.png', 2390080493, 100, 2999550460, 8], ['label_train_000003.png', 2390080676, 100, 2999550460, 8], ['label_train_000004.png', 2390080859, 100, 2999550460, 8], ['label_train_000005.png', 2390081042, 100, 2999550460, 8], ['label_train_000006.png', 2390081225, 100, 2999550460, 8], ['label_train_000007.png', 2390081408, 100, 2999550460, 8], ['label_train_000008.png', 2390081591, 100, 2999550460, 8], ['label_train_000010.png', 2390081774, 438, 1555067822, 8], ['label_train_000011.png', 2390082295, 100, 2999550460, 8], ['label_train_000012.png', 2390082478, 100, 2999550460, 8], ['label_train_000013.png', 2390082661, 952, 1328052376, 8], ['label_train_000014.png', 2390083696, 2291, 3163188887, 8], ['label_train_000015.png', 2390086070, 2031, 2751982449, 8], ['label_train_000016.png', 2390088184, 1297, 1847277772, 8], ['label_train_000017.png', 2390089564, 538, 3817717944, 8], ['label_train_000018.png', 2390090185, 100, 2999550460, 8], ['label_train_000019.png', 2390090368, 100, 2999550460, 8], ['label_train_000020.png', 2390090551, 100, 2999550460, 8], ['label_train_000021.png', 2390090734, 276, 4071913944, 8], ['label_train_000022.png', 2390091093, 894, 2919888589, 8], ['label_train_000023.png', 2390092070, 1200, 2487209562, 8], ['label_train_000024.png', 2390093353, 762, 3139140739, 8], ['label_train_000025.png', 2390094198, 1564, 3963776727, 8], ['label_train_000026.png', 2390095845, 1812, 1893174027, 8], ['label_train_000027.png', 2390097740, 1709, 1950521863, 8], ['label_train_000028.png', 2390099532, 1878, 3493948625, 8], ['label_train_000029.png', 2390101493, 534, 726600383, 8], ['label_train_000030.png', 2390102110, 1468, 4236544079, 8], ['label_train_000031.png', 2390103661, 1474, 4115695769, 8], ['label_train_000032.png', 2390105218, 1353, 2176414456, 8], ['label_train_000033.png', 2390106654, 100, 2999550460, 8], ['label_train_000034.png', 2390106837, 100, 2999550460, 8], ['label_train_000035.png', 2390107020, 100, 2999550460, 8], ['label_train_000037.png', 2390107203, 1012, 4291794748, 8], ['label_train_000038.png', 2390108298, 1060, 2949945440, 8], ['label_train_000039.png', 2390109441, 1124, 4195256489, 8], ['label_train_000040.png', 2390110648, 893, 3660290520, 8], ['label_train_000041.png', 2390111624, 1803, 4238991757, 8], ['label_train_000042.png', 2390113510, 2201, 741707555, 8], ['label_train_000043.png', 2390115794, 3354, 140213478, 8], ['label_train_000044.png', 2390119231, 3072, 1250980288, 8], ['label_train_000045.png', 2390122386, 1546, 510353524, 8], ['label_train_000046.png', 2390124015, 951, 2430037079, 8], ['label_train_000047.png', 2390125049, 2263, 4027518757, 8], ['label_train_000048.png', 2390127395, 1405, 1710091995, 8], ['label_train_000049.png', 2390128883, 596, 1442003066, 8], ['label_train_000050.png', 2390129562, 1592, 603415895, 8]]], 'val': [[['A_val_000001.png', 2404058637, 143371, 1556739748, 8], ['A_val_000002.png', 2404202083, 152635, 779315733, 8], ['A_val_000003.png', 2404354793, 158632, 3395441271, 8], ['A_val_000004.png', 2404513500, 157817, 248554510, 8], ['A_val_000005.png', 2404671392, 155009, 791118152, 8], ['A_val_000006.png', 2404826476, 158031, 667232728, 8], ['A_val_000007.png', 2404984582, 159526, 3728102205, 8], ['A_val_000008.png', 2405144183, 148538, 4009307655, 8], ['A_val_000009.png', 2405292796, 151823, 3818183681, 8], ['A_val_000010.png', 2405444694, 157625, 2327212954, 8], ['A_val_000011.png', 2405602394, 155580, 1331547705, 8], ['A_val_000012.png', 2405758049, 154145, 1575092600, 8]], [['B_val_000001.png', 2588691029, 132705, 2634146033, 8], ['B_val_000002.png', 2588823809, 144984, 1856821178, 8], ['B_val_000003.png', 2588968868, 152860, 2894080900, 8], ['B_val_000004.png', 2589121803, 149903, 39450870, 8], ['B_val_000005.png', 2589271781, 136459, 2279109915, 8], ['B_val_000006.png', 2589408315, 143927, 1103202807, 8], ['B_val_000007.png', 2589552317, 147213, 3112589982, 8], ['B_val_000008.png', 2589699605, 139822, 96610529, 8], ['B_val_000009.png', 2589839502, 135553, 3772484547, 8], ['B_val_000010.png', 2589975130, 149604, 2136777036, 8], ['B_val_000011.png', 2590124809, 146351, 3662513293, 8], ['B_val_000012.png', 2590271235, 141924, 1936913045, 8]], [['label_val_000001.png', 2763054881, 370, 428177871, 8], ['label_val_000002.png', 2763055330, 411, 1829087503, 8], ['label_val_000003.png', 2763055820, 456, 4047328694, 8], ['label_val_000004.png', 2763056355, 707, 765246830, 8], ['label_val_000005.png', 2763057141, 100, 2999550460, 8], ['label_val_000006.png', 2763057320, 100, 2999550460, 8], ['label_val_000007.png', 2763057499, 100, 2999550460, 8], ['label_val_000008.png', 2763057678, 100, 2999550460, 8], ['label_val_000009.png', 2763057857, 100, 2999550460, 8], ['label_val_000010.png', 2763058036, 100, 2999550460, 8], ['label_val_000011.png', 2763058215, 100, 2999550460, 8], ['label_val_000012.png', 2763058394, 100, 2999550460, 8]], [['LEVIR-MCI-dataset_LevirCCcaptions.json', 2765597613, 978542, 2977310796, 8]]], 'test': [[['A_test_000001.png', 225, 138308, 3396631189, 8], ['A_test_000002.png', 138610, 133499, 3049431526, 8], ['A_test_000003.png', 272186, 124800, 2892336079, 8], ['A_test_000004.png', 397063, 150232, 3600332351, 8], ['A_test_000005.png', 547372, 149300, 4029008913, 8], ['A_test_000006.png', 696749, 149059, 4273517778, 8], ['A_test_000007.png', 845885, 138270, 2806939728, 8], ['A_test_000008.png', 984232, 147230, 2500307388, 8], ['A_test_000009.png', 1131539, 156767, 360440625, 8], ['A_test_000010.png', 1288383, 149649, 2344896297, 8], ['A_test_000011.png', 1438109, 152383, 4051296642, 8], ['A_test_000012.png', 1590569, 151185, 81817331, 8], ['A_test_000013.png', 1741831, 136832, 1262969035, 8], ['A_test_000014.png', 1878740, 149530, 1121027005, 8], ['A_test_000015.png', 2028347, 154581, 39993072, 8], ['A_test_000016.png', 2183005, 154443, 2181255722, 8], ['A_test_000017.png', 2337525, 142950, 1860001997, 8], ['A_test_000018.png', 2480552, 151282, 3574984717, 8], ['A_test_000019.png', 2631911, 149121, 3946867892, 8], ['A_test_000020.png', 2781109, 150517, 706848199, 8], ['A_test_000021.png', 2931703, 149371, 825104504, 8], ['A_test_000022.png', 3081151, 131472, 4155336721, 8], ['A_test_000023.png', 3212700, 147144, 3792422101, 8], ['A_test_000024.png', 3359921, 148292, 3836433230, 8], ['A_test_000025.png', 3508290, 145294, 212336640, 8], ['A_test_000026.png', 3653661, 131285, 3805737384, 8], ['A_test_000029.png', 3785023, 153701, 285931217, 8], ['A_test_000031.png', 3938801, 145476, 1301479693, 8], ['A_test_000032.png', 4084354, 162717, 2941205177, 8], ['A_test_000033.png', 4247148, 165358, 3721434131, 8], ['A_test_000034.png', 4412583, 165099, 4006894260, 8], ['A_test_000035.png', 4577759, 165260, 15095874, 8]], [['B_test_000001.png', 273006431, 126174, 1776652373, 8], ['B_test_000002.png', 273132682, 123761, 3194546222, 8], ['B_test_000003.png', 273256520, 112501, 2821982313, 8], ['B_test_000004.png', 273369098, 151271, 1561233864, 8], ['B_test_000005.png', 273520446, 146268, 3716386455, 8], ['B_test_000006.png', 273666791, 143289, 1840686228, 8], ['B_test_000007.png', 273810157, 135916, 196369823, 8], ['B_test_000008.png', 273946150, 143843, 1139117182, 8], ['B_test_000009.png', 274090070, 153151, 2206423584, 8], ['B_test_000010.png', 274243298, 145261, 3789242576, 8], ['B_test_000011.png', 274388636, 151933, 2207665500, 8], ['B_test_000012.png', 274540646, 144665, 1005257373, 8], ['B_test_000013.png', 274685388, 120435, 4033190986, 8], ['B_test_000014.png', 274805900, 138754, 1817626270, 8], ['B_test_000015.png', 274944731, 146668, 3535278638, 8], ['B_test_000016.png', 275091476, 148237, 2787203091, 8], ['B_test_000017.png', 275239790, 147239, 1407454389, 8], ['B_test_000018.png', 275387106, 147013, 2935272438, 8], ['B_test_000019.png', 275534196, 145197, 4024266926, 8], ['B_test_000020.png', 275679470, 144847, 3141885047, 8], ['B_test_000021.png', 275824394, 142802, 1603738275, 8], ['B_test_000022.png', 275967273, 118590, 3837663919, 8], ['B_test_000023.png', 276085940, 139099, 3143604998, 8], ['B_test_000024.png', 276225116, 136643, 1258070327, 8], ['B_test_000025.png', 276361836, 143702, 2293327066, 8], ['B_test_000026.png', 276505615, 129610, 3952493020, 8], ['B_test_000029.png', 276635302, 149922, 2370977614, 8], ['B_test_000031.png', 276785301, 133499, 3276682888, 8], ['B_test_000032.png', 276918877, 161688, 1627820255, 8], ['B_test_000033.png', 277080642, 149417, 3848223075, 8], ['B_test_000034.png', 277230136, 157517, 2955340054, 8], ['B_test_000035.png', 277387730, 156884, 2157562153, 8]], [['label_test_000001.png', 525376865, 100, 2999550460, 8], ['label_test_000002.png', 525377046, 100, 2999550460, 8], ['label_test_000003.png', 525377227, 100, 2999550460, 8], ['label_test_000004.png', 525377408, 3357, 1046407053, 8], ['label_test_000005.png', 525380846, 100, 2999550460, 8], ['label_test_000006.png', 525381027, 100, 2999550460, 8], ['label_test_000007.png', 525381208, 100, 2999550460, 8], ['label_test_000008.png', 525381389, 100, 2999550460, 8], ['label_test_000009.png', 525381570, 100, 2999550460, 8], ['label_test_000010.png', 525381751, 100, 2999550460, 8], ['label_test_000011.png', 525381932, 100, 2999550460, 8], ['label_test_000012.png', 525382113, 100, 2999550460, 8], ['label_test_000013.png', 525382294, 100, 2999550460, 8], ['label_test_000014.png', 525382475, 100, 2999550460, 8], ['label_test_000015.png', 525382656, 100, 2999550460, 8], ['label_test_000016.png', 525382837, 100, 2999550460, 8], ['label_test_000017.png', 525383018, 2291, 3345065750, 8], ['label_test_000018.png', 525385390, 2213, 4243249224, 8], ['label_test_000019.png', 525387684, 3204, 1362812219, 8], ['label_test_000020.png', 525390969, 984, 1860028039, 8], ['label_test_000021.png', 525392034, 100, 2999550460, 8], ['label_test_000022.png', 525392215, 100, 2999550460, 8], ['label_test_000023.png', 525392396, 100, 2999550460, 8], ['label_test_000024.png', 525392577, 100, 2999550460, 8], ['label_test_000025.png', 525392758, 100, 2999550460, 8], ['label_test_000026.png', 525392939, 100, 2999550460, 8], ['label_test_000029.png', 525393120, 100, 2999550460, 8], ['label_test_000031.png', 525393301, 100, 2999550460, 8], ['label_test_000032.png', 525393482, 643, 4020061353, 8], ['label_test_000033.png', 525394206, 100, 2999550460, 8], ['label_test_000034.png', 525394387, 100, 2999550460, 8], ['label_test_000035.png', 525394568, 100, 2999550460, 8]]]}
def group_read(items):
    lo=min(i[1] for i in items)
    hi=max(i[1]+i[2]+300 for i in items)
    buf=subprocess.check_output(['curl','-fsSL','--max-time','90','--retry','2','-r',f'{lo}-{hi}',url])
    if len(buf)!=hi-lo+1: raise IOError('Range unavailable. Try Colab or use the local folder option.')
    for name,offset,length,crc,method in items:
        p=offset-lo
        assert buf[p:p+4]==b'PK\x03\x04'
        p+=30+sum(struct.unpack_from('<HH',buf,p+26))
        raw=buf[p:p+length]
        if method==8: raw=zlib.decompress(raw,-15)
        if zlib.crc32(raw)!=crc: raise IOError('Dataset checksum changed')
        Path(name).write_bytes(raw)
def load(split):
    jobs=[g for g in index[split] if not all(Path(i[0]).exists() for i in g)]
    with ThreadPoolExecutor(4) as pool: list(pool.map(group_read,jobs))
    return [i[0][2:] for i in index[split][0]]
if __name__ == "__main__":
    names=load('val')
    print('Validation pairs',len(names))

# %% Cell 4
def pair(name):
    a,b=[np.array(Image.open(d+'_'+name).convert('RGB')) for d in ('A','B')]
    assert a.shape==b.shape
    return a,b

def detect(a,b,threshold=42):
    delta=b.astype(float)-a
    delta-=np.median(delta,axis=(0,1))
    score=ndi.gaussian_filter(np.abs(delta).mean(2),2)
    labels,n=ndi.label(score>threshold)
    sizes=np.bincount(labels.ravel())
    keep=sizes>=120
    keep[0]=False
    return keep[labels]

def explain(mask):
    fraction=mask.mean()
    if fraction<0.005 or fraction>0.35:
        return 'Review required. Evidence is too sparse or widespread.',None
    blocks=np.array([[c.sum() for c in np.array_split(r,3,axis=1)] for r in np.array_split(mask,3)])
    i,j=np.unravel_index(blocks.argmax(),blocks.shape)
    location=['upper left','upper centre','upper right','middle left','centre','middle right','lower left','lower centre','lower right'][3*i+j]
    point=(int((i+.5)*mask.shape[0]/3),int((j+.5)*mask.shape[1]/3))
    return f'From A to B, {fraction:.1%} of pixels were flagged. The {location} region has the most flagged pixels.',point

def truth(name):
    return np.array(Image.open('label_'+name).convert('L'))>0

def benchmark(files,threshold=42,output=None,method=detect):
    totals=np.zeros(3,dtype=int)
    rows=[]
    for name in files:
        mask=method(*pair(name),threshold)
        sentence,p=explain(mask)
        gt=truth(name)
        tp,fp,fn=(int(x.sum()) for x in [mask&gt,mask&~gt,~mask&gt])
        totals+=[tp,fp,fn]
        # Count a hit if any labelled pixel falls in the most flagged grid cell.
        hit=''
        if p is not None:
            i,j=[int(3*x/d) for x,d in zip(p,mask.shape)]
            hit=int(np.array_split(np.array_split(gt,3)[i],3,axis=1)[j].any())
        rows.append(dict(pair=name,has_change=int(gt.any()),tp=tp,fp=fp,fn=fn,caption=sentence,
                         grid_hit=hit,all_claims_supported='',any_hallucination='',notes=''))
    tp,fp,fn=totals
    hits=[r['grid_hit'] for r in rows if r['grid_hit']!='']
    print(f'{len(files)} pairs | {sum(r["has_change"] for r in rows)} changed | pixel F1 {2*tp/max(1,2*tp+fp+fn):.3f} | grid hits {sum(hits)}/{len(hits)} issued | reviews {len(files)-len(hits)}')
    if output:
        with open(output,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows
if __name__ == "__main__":
    assert not detect(*[pair(names[0])[0]]*2).any()
    assert explain(np.zeros((256,256),bool))[1] is None
    validation=benchmark(names,output='validation.csv')

# %% Cell 6
# Frozen BIT detector: replaces the Random Forest training cell.
# Run this cell after the dataset-loading and helper-function cells.

import os, sys, subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from PIL import Image

if __name__ == "__main__":
    # 1) Get the official BIT implementation.
    BIT_REPO = Path("BIT_CD")
    if not BIT_REPO.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/justchenhao/BIT_CD.git", str(BIT_REPO)],
            check=True
        )

    if str(BIT_REPO.resolve()) not in sys.path:
        sys.path.insert(0, str(BIT_REPO.resolve()))

    # The upstream implementation imports einops.
    try:
        import einops
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "einops==0.3.0"])
        import einops

    from models.networks import define_G

    # 2) Select device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("BIT device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # 3) Download the official LEVIR pretrained checkpoint.
    # Official BIT README links this checkpoint as best_ckpt.pt.
    CHECKPOINT_DIR = Path("checkpoints/BIT_LEVIR")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH = CHECKPOINT_DIR / "best_ckpt.pt"

    if not CHECKPOINT_PATH.exists():
        try:
            import gdown
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
            import gdown

        BIT_GDRIVE_ID = "1IVdF5a3e1_7DiSndtMkhpZuCSgDLLFcg"
        gdown.download(
            id=BIT_GDRIVE_ID,
            output=str(CHECKPOINT_PATH),
            quiet=False
        )

    if not CHECKPOINT_PATH.exists() or CHECKPOINT_PATH.stat().st_size < 1_000_000:
        raise FileNotFoundError(
            f"BIT checkpoint was not downloaded correctly: {CHECKPOINT_PATH}. "
            "Download best_ckpt.pt from the official BIT repository and place it there."
        )

    # 4) Build the exact BIT architecture used by the official demo checkpoint.
    # Do not change net_G unless you also have a checkpoint trained for that architecture.
    bit_args = SimpleNamespace(
        net_G="base_transformer_pos_s4_dd8_dedim8",
        gpu_ids=[]
    )
    net_G = define_G(args=bit_args, gpu_ids=[])

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    if "model_G_state_dict" not in checkpoint:
        raise KeyError(
            "Unexpected checkpoint format. Expected key 'model_G_state_dict'; "
            f"found keys: {list(checkpoint.keys())[:20]}"
        )

    net_G.load_state_dict(checkpoint["model_G_state_dict"], strict=True)
    net_G = net_G.to(device)
    net_G.eval()

    # Freeze parameters explicitly. No optimizer or fine-tuning is performed.
    for parameter in net_G.parameters():
        parameter.requires_grad_(False)

    print("Loaded pretrained BIT checkpoint:", CHECKPOINT_PATH)
    print("Parameters:", sum(p.numel() for p in net_G.parameters()) / 1e6, "million")

# 5) Preprocess exactly as the official BIT data pipeline:
# RGB -> float [0,1] -> normalize with mean=0.5, std=0.5 -> [-1,1].
BIT_IMAGE_SIZE = 256

def bit_tensor(img):
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 RGB image, received {img.shape}")

    if img.shape[:2] != (BIT_IMAGE_SIZE, BIT_IMAGE_SIZE):
        pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
        pil = pil.resize(
            (BIT_IMAGE_SIZE, BIT_IMAGE_SIZE),
            resample=Image.Resampling.BICUBIC
        )
        img = np.asarray(pil)

    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
    x = x / 255.0
    x = (x - 0.5) / 0.5
    return x.unsqueeze(0).to(device)

# 6) Return BIT's changed-class probability map.
@torch.inference_mode()
def bit_probability(a, b):
    original_shape = a.shape[:2]

    if a.shape != b.shape:
        raise ValueError(f"Before/after shapes differ: {a.shape} vs {b.shape}")

    img_a = bit_tensor(a)
    img_b = bit_tensor(b)

    logits = net_G(img_a, img_b)

    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    if logits.ndim != 4 or logits.shape[1] != 2:
        raise RuntimeError(
            f"Expected BIT logits shaped [1, 2, H, W], got {tuple(logits.shape)}"
        )

    # Class 1 is the changed class in the official binary change-detection setup.
    probability = torch.softmax(logits, dim=1)[:, 1:2]

    if probability.shape[-2:] != original_shape:
        probability = F.interpolate(
            probability,
            size=original_shape,
            mode="bilinear",
            align_corners=False
        )

    return probability[0, 0].float().cpu().numpy()

# 7) Keep the same detector interface used by GeoReason's benchmark,
# five-view shift experiment, grid voting, and final evaluation.
def learned(a, b, threshold):
    probability = bit_probability(a, b)
    return probability >= threshold

if __name__ == "__main__":
    # Preserve the original split names for the untouched-test exclusion check.
    train_names = load("train")
    test_names = load("test")

# Tune threshold only on the existing 12-pair validation set.
def f1(rows):
    tp, fp, fn = [sum(r[k] for r in rows) for k in ("tp", "fp", "fn")]
    return 2 * tp / max(1, 2 * tp + fp + fn)

if __name__ == "__main__":
    scores = {}
    for q in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        scores[q] = f1(benchmark(names, q, method=learned))

    best = max(scores, key=scores.get)
    print("Validation threshold scores:", scores)
    print("Selected validation threshold:", best)

    # Keep the existing captions dictionary for the later optional language experiment.
    with open("LEVIR-MCI-dataset_LevirCCcaptions.json") as f:
        refs = {
            x["filename"]: [s["raw"].strip() for s in x["sentences"]]
            for x in json.load(f)["images"]
        }

# %% Cell 8
# GeoReason: use only the level of location detail that survives small shifts.
cells=['upper left','upper centre','upper right','middle left','centre','middle right','lower left','lower centre','lower right']
bands=['upper third','middle horizontal third','lower third','left third','middle vertical third','right third']
def decide(votes):
    assert len(votes)==5
    valid=[v for v in votes if v is not None]
    for c in range(9):
        if valid.count(c)>=4: return 'cell',cells[c],[c]
    for k in range(6):
        ids=[c for c in range(9) if (c//3==k if k<3 else c%3==k-3)]
        if sum(v in ids for v in valid)>=4: return 'band',bands[k],ids
    return 'review','no stable location',[]
if __name__ == "__main__":
    assert decide([0,0,0,0,None])[0]=='cell'
    assert decide([0,1,2,1,None])[1]=='upper third'
    assert decide([2,5,8,8,None])[1]=='right third'
    assert decide([0,4,8,None,None])[0]=='review'

def shift(img,dy,dx):
    h,w=img.shape[:2]
    # Reflect at the border so opposite edges cannot wrap into the frame.
    return np.pad(img,((2,2),(2,2),(0,0)),mode='reflect')[2-dy:2-dy+h,2-dx:2-dx+w]

def sizes(m):
    return np.array([c.sum() for r in np.array_split(m,3) for c in np.array_split(r,3,axis=1)])

def predict_location(name):
    return predict_images(*pair(name))

def predict_images(a,b):
    votes=[]
    for dy,dx in [(0,0),(-2,0),(2,0),(0,-2),(0,2)]:
        m=learned(a,shift(b,dy,dx),best)
        votes.append(int(sizes(m).argmax()) if .005<=m.mean()<=.35 else None)
    level,where,ids=decide(votes)
    message='Review required. The detector cannot reliably locate a change.' if not ids else f'The detector flags a possible change in the {where} of the image.'
    return votes,level,where,ids,message

def evaluate_location(name):
    votes,level,where,ids,message=predict_location(name)
    gt=sizes(truth(name)) # Only after prediction
    targets=set(np.flatnonzero(gt==gt.max())) if gt.max()>0 else set()
    hit=lambda regions: int(bool(targets.intersection(regions))) if regions else ''
    return dict(pair=name,changed=int(bool(targets)),votes=str(votes),level=level,where=where,
                single_hit=hit(votes[:1] if votes[0]!=None else []),adaptive_hit=hit(ids),
                strict_hit=hit(ids if level=='cell' else []),caption=message)
def run_gate(files):
    rows=[evaluate_location(n) for n in files]
    with open('GeoReason_locations.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for k in ['single_hit','strict_hit','adaptive_hit']:
        issued=[r[k] for r in rows if r[k]!='']
        print(k,'correct',sum(issued),'issued',len(issued),'total',len(rows))
    for r in rows:
        if r['level']!='review' or r['changed']:print(r['pair'],r['votes'],r['caption'])
    return rows
if __name__ == "__main__":
    probe=np.zeros((256,256),bool)
    probe[:30,220:]=True
    assert sizes(probe).argmax()==2
    pilot_locations=run_gate(names+test_names)

# %% Cell 10
#@title Inspect a pair and its five location votes
sample = 3 #@param {type:"slider",min:1,max:12,step:1}
reveal = True #@param {type:"boolean"}
def inspect_pair(name,reveal=False):
    a,b=pair(name)
    votes,level,where,ids,caption=predict_location(name)
    m=learned(a,b,best)
    overlay=b.copy()
    overlay[m]=.45*b[m]+.55*np.array([255,90,22])
    panels=[('A   Earlier',a),('B   Later',b),('Original mask + vote',overlay)]
    if reveal: panels.append(('Reference for scoring',truth(name)))
    fig,axs=plt.subplots(1,len(panels),figsize=(14,4))
    for ax,(label,img) in zip(axs,panels):
        ax.imshow(img,cmap='gray',**({'vmin':0,'vmax':1} if img.ndim==2 else {}))
        ax.set_title(label,loc='left',color='#135766')
        ax.axis('off')
    for pos in (85.5,170.5):
        axs[2].axvline(pos,color='white',alpha=.7)
        axs[2].axhline(pos,color='white',alpha=.7)
    bounds=[-.5,85.5,170.5,255.5]
    for c in ids:
        i,j=divmod(c,3)
        axs[2].add_patch(plt.Rectangle((bounds[j],bounds[i]),bounds[j+1]-bounds[j],bounds[i+1]-bounds[i],fill=False,edgecolor='cyan',linewidth=2))
    plt.tight_layout()
    plt.show()
    print(name,caption)
    print('Original, up, down, left, right:',[cells[v] if v is not None else 'no vote' for v in votes])
    if reveal:print('Reference for human review only:',refs[name][0])
if __name__ == "__main__":
    inspect_pair(names[sample-1],reveal)
    print('Illustrative votes only, not dataset results')
    for v in [[0,0,0,1,0],[0,1,2,0,1],[0,1,4,6,None]]:
        print([cells[x] if x is not None else 'no vote' for x in v], '=>',decide(v)[1])

# %% Cell 12
fresh=[[['A_test_001635.png', 210332297, 103606, 38575061, 8]], [['B_test_001635.png', 465935718, 133835, 1561296485, 8]], [['label_test_001635.png', 527184822, 100, 2999550460, 8]], [['A_test_000782.png', 115340791, 132890, 290662187, 8]], [['B_test_000782.png', 379763013, 147849, 1899829380, 8]], [['label_test_000782.png', 526368287, 100, 2999550460, 8]], [['A_test_000145.png', 20819559, 136792, 521758556, 8]], [['B_test_000145.png', 292480400, 156683, 206265752, 8]], [['label_test_000145.png', 525468565, 100, 2999550460, 8]], [['A_test_001005.png', 139602071, 102280, 4092793883, 8]], [['B_test_001005.png', 401418467, 64074, 2303275541, 8]], [['label_test_001005.png', 526511279, 100, 2999550460, 8]], [['A_test_000138.png', 19697693, 163193, 2421781750, 8]], [['B_test_000138.png', 291444117, 148011, 98579126, 8]], [['label_test_000138.png', 525466676, 100, 2999550460, 8]], [['A_test_000183.png', 25507956, 127267, 3710675540, 8]], [['B_test_000183.png', 297933215, 138268, 2567562776, 8]], [['label_test_000183.png', 525507886, 100, 2999550460, 8]], [['A_test_000544.png', 81313556, 159114, 1831090226, 8]], [['B_test_000544.png', 349930255, 150899, 270331119, 8]], [['label_test_000544.png', 526002756, 2523, 3161023904, 8]], [['A_test_001030.png', 142116464, 112085, 2598233200, 8]], [['B_test_001030.png', 403327334, 85270, 325956901, 8]], [['label_test_001030.png', 526521452, 100, 2999550460, 8]], [['A_test_000851.png', 123342678, 119381, 2796050135, 8]], [['B_test_000851.png', 387078500, 111824, 4169866341, 8]], [['label_test_000851.png', 526430886, 1669, 3939968113, 8]], [['A_test_000805.png', 118064167, 136623, 3713766505, 8]], [['B_test_000805.png', 382312159, 86028, 2129480668, 8]], [['label_test_000805.png', 526399528, 168, 126845935, 8]], [['A_test_001505.png', 196874730, 158299, 719959952, 8]], [['B_test_001505.png', 452717005, 139314, 559381020, 8]], [['label_test_001505.png', 527070887, 875, 269440332, 8]], [['A_test_001886.png', 242391427, 168711, 1725031993, 8]], [['B_test_001886.png', 494973314, 150858, 2185243830, 8]], [['label_test_001886.png', 527383013, 2298, 2054386997, 8]], [['A_test_001170.png', 158454284, 128243, 2417865272, 8]], [['B_test_001170.png', 418479060, 143809, 1144523704, 8]], [['label_test_001170.png', 526754726, 3385, 3557783173, 8]], [['A_test_000375.png', 53819212, 157828, 2982438259, 8]], [['B_test_000375.png', 324901363, 154909, 1854369272, 8]], [['label_test_000375.png', 525780300, 648, 4097238991, 8]], [['A_test_000881.png', 126480024, 124160, 3880274443, 8]], [['B_test_000881.png', 390269629, 126882, 3256387119, 8]], [['label_test_000881.png', 526472130, 100, 2999550460, 8]], [['A_test_001826.png', 234162978, 161554, 3023635282, 8]], [['B_test_001826.png', 488245180, 154508, 1242919694, 8]], [['label_test_001826.png', 527310531, 5078, 799862121, 8]], [['A_test_000386.png', 55569753, 169997, 3211801310, 8]], [['B_test_000386.png', 326568946, 150069, 3464003995, 8]], [['label_test_000386.png', 525795470, 295, 588358906, 8]], [['A_test_001799.png', 230433576, 154860, 229326480, 8]], [['B_test_001799.png', 484956952, 133134, 2915078528, 8]], [['label_test_001799.png', 527287775, 1049, 1352361916, 8]], [['A_test_001526.png', 198956605, 154535, 4288802562, 8]], [['B_test_001526.png', 454554415, 133752, 662764873, 8]], [['label_test_001526.png', 527079785, 100, 2999550460, 8]], [['A_test_000248.png', 33978744, 160730, 1464443751, 8]], [['B_test_000248.png', 307049179, 139985, 2261670093, 8]], [['label_test_000248.png', 525603422, 555, 553628325, 8]], [['A_test_001640.png', 210854920, 98415, 1148639869, 8]], [['B_test_001640.png', 466659234, 141645, 3945675479, 8]], [['label_test_001640.png', 527190940, 2807, 3973556282, 8]], [['A_test_000439.png', 64291460, 172840, 3045970306, 8]], [['B_test_000439.png', 334394730, 146749, 3944987531, 8]], [['label_test_000439.png', 525846551, 100, 2999550460, 8]], [['A_test_002038.png', 259755216, 94843, 3084749442, 8]], [['B_test_002038.png', 512801906, 104456, 855118208, 8]], [['label_test_002038.png', 527488588, 100, 2999550460, 8]], [['A_test_001038.png', 142976631, 122886, 3739724237, 8]], [['B_test_001038.png', 403976916, 97127, 4271934434, 8]], [['label_test_001038.png', 526524176, 100, 2999550460, 8]], [['A_test_001254.png', 170665205, 169639, 1294157624, 8]], [['B_test_001254.png', 429461232, 149966, 1371109913, 8]], [['label_test_001254.png', 526856208, 100, 2999550460, 8]], [['A_test_000226.png', 30478237, 167696, 4244833937, 8]], [['B_test_000226.png', 303959246, 151230, 731143122, 8]], [['label_test_000226.png', 525586539, 234, 2387800281, 8]], [['A_test_000046.png', 5710809, 167385, 390857421, 8]], [['B_test_000046.png', 278467049, 158372, 2169443618, 8]], [['label_test_000046.png', 525396168, 535, 1730775576, 8]], [['A_test_001312.png', 179536043, 162724, 1461221925, 8]], [['B_test_001312.png', 436751851, 149664, 823749061, 8]], [['label_test_001312.png', 526912016, 3023, 1300785108, 8]], [['A_test_001592.png', 205498681, 163471, 1865407068, 8]], [['B_test_001592.png', 460414328, 151619, 1428350043, 8]], [['label_test_001592.png', 527098843, 4898, 2042950087, 8]], [['A_test_000997.png', 138698335, 132933, 1340083565, 8]], [['B_test_000997.png', 400607882, 122936, 3174845253, 8]], [['label_test_000997.png', 526507292, 268, 961914086, 8]], [['A_test_001286.png', 175752105, 166652, 3257591448, 8]], [['B_test_001286.png', 433778794, 132036, 157494682, 8]], [['label_test_001286.png', 526897676, 100, 2999550460, 8]], [['A_test_001988.png', 253960407, 107451, 2885265592, 8]], [['B_test_001988.png', 506368667, 111141, 4123900945, 8]], [['label_test_001988.png', 527458658, 100, 2999550460, 8]], [['A_test_002022.png', 257955320, 110525, 871982032, 8]], [['B_test_002022.png', 510838422, 139935, 2588481820, 8]], [['label_test_002022.png', 527485457, 100, 2999550460, 8]], [['A_test_002061.png', 262642240, 97817, 896782438, 8]], [['B_test_002061.png', 515676061, 129840, 2665218582, 8]], [['label_test_002061.png', 527492965, 100, 2999550460, 8]], [['A_test_001308.png', 178842646, 169837, 435168589, 8]], [['B_test_001308.png', 436188564, 139620, 181724264, 8]], [['label_test_001308.png', 526909813, 457, 2690248998, 8]], [['A_test_001068.png', 146438096, 119072, 742712780, 8]], [['B_test_001068.png', 406575560, 148320, 2836840620, 8]], [['label_test_001068.png', 526545621, 4688, 2031131174, 8]], [['A_test_001730.png', 220914920, 162167, 3720634211, 8]], [['B_test_001730.png', 477179638, 136062, 316347191, 8]], [['label_test_001730.png', 527258037, 100, 2999550460, 8]], [['A_test_002127.png', 271666248, 107082, 2042720433, 8]], [['B_test_002127.png', 524238358, 102364, 572137135, 8]], [['label_test_002127.png', 527504969, 100, 2999550460, 8]], [['A_test_000225.png', 30311237, 166923, 3096488637, 8]], [['B_test_000225.png', 303806759, 152410, 974939541, 8]], [['label_test_000225.png', 525586358, 100, 2999550460, 8]], [['A_test_001933.png', 248693559, 119708, 2784033299, 8]], [['B_test_001933.png', 500559894, 144628, 2813119736, 8]], [['label_test_001933.png', 527434796, 3470, 948775754, 8]]]
#@title Run the separate 40-pair study only after freezing the protocol
RUN_FINAL = False #@param {type:"boolean"}
def final_study():
    files=[g[0][0][2:] for g in fresh if g[0][0].startswith('A_')]
    assert len(set(files))==40 and not set(files).intersection(names+test_names+train_names)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(group_read,[g for g in fresh if not Path(g[0][0]).exists()]))
    assert sum(truth(n).any() for n in files)==20
    benchmark(files,best,'GeoReason_pixel_audit.csv',learned)
    rows=run_gate(files)
    def count(key):return sum(r[key]!='' for r in rows)
    def wrong(key):return sum(r[key]==0 for r in rows)
    gain=sum(r['level']=='band' and r['adaptive_hit']==1 for r in rows)
    print('Correct strips recovered:',gain)
    for level in ('cell','band','review'):
        group=[r for r in rows if r['level']==level]
        print(level,len(group),'correct locations',sum(r['adaptive_hit']==1 for r in group),'unchanged pairs',sum(not r['changed'] for r in group))
    supported=(gain>=1 and wrong('adaptive_hit')<=wrong('single_hit') and count('single_hit')>0 and count('adaptive_hit')>=.8*count('single_hit'))
    print('Pilot criteria met:',supported)
    return rows
if __name__ == "__main__":
    if RUN_FINAL:
        final_rows=final_study()

# %% Cell 15
def control(files):
    rows=[]
    for name in files:
        a,_=pair(name)
        v,level,where,_,_=predict_images(a,shift(a,0,2))
        rows.append(dict(pair=name,votes=str(v),location=where,
                         single_alarm=int(v[0] is not None),
                         strict_alarm=int(level=='cell'),
                         adaptive_alarm=int(level!='review')))
    if not rows: raise ValueError('Select at least one pair')
    with open('GeoReason_shift_controls.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for k in ['single_alarm','strict_alarm','adaptive_alarm']:
        print(k,sum(r[k] for r in rows),'of',len(rows))
    return rows
if __name__ == "__main__":
    if RUN_FINAL:
        controls=control([r['pair'] for r in final_rows])
    else:
        print('Enable RUN_FINAL in section 6 and run it first to score the 40 controls.')

