"""Training sentences for QAD (disjoint from labbase_eval.EN/ZH test set and qlab CALIB/EVAL): template combinatorics + seeded sampling."""
import random
EN_S = ["The old librarian", "Our new neighbor", "A young engineer", "The head chef", "My younger brother", "The city council",
        "A group of students", "The night-shift nurse", "Our team captain", "The visiting professor"]
EN_V = ["carefully explained why the schedule had to change", "forgot to lock the back door again", "spent the whole weekend repairing the bicycle",
        "announced that the festival would begin an hour earlier", "quietly walked along the river before breakfast",
        "wrote three long letters to friends living overseas", "refused to leave until every question was answered",
        "cooked a huge pot of soup for the entire street", "found an unexpected note inside the library book",
        "promised to return the borrowed camera by Friday"]
EN_T = ["", " after the heavy rain stopped", " just before the lights went out", " while the radio played softly", " even though nobody asked",
        " during the long afternoon", " as the train pulled into the station"]
ZH_S = ["隔壁的老先生", "我们的新同事", "年轻的工程师", "社区的志工", "我的表弟", "市政府的发言人", "实验室的学生们", "夜班的护理师", "球队的队长", "来访的教授"]
ZH_V = ["仔细解释了为什么行程必须更改", "又忘记把后门锁好", "整个周末都在修理那辆脚踏车", "宣布庆典将提前一个小时开始", "早餐前安静地沿着河边走了一圈",
        "给远在国外的朋友写了三封长信", "直到每个问题都得到回答才肯离开", "煮了一大锅汤分给整条街的邻居", "在图书馆的书里发现一张意外的纸条", "答应星期五以前归还借来的相机"]
ZH_T = ["", "，那时大雨刚刚停", "，就在灯熄灭之前", "，收音机里轻轻播放着音乐", "，虽然没有人要求他", "，在漫长的下午", "，火车正好进站"]

def sentences(n_en=70, n_zh=70, seed=0):
    r = random.Random(seed)
    en = {f"{r.choice(EN_S)} {r.choice(EN_V)}{r.choice(EN_T)}." for _ in range(n_en * 3)}
    zh = {f"{r.choice(ZH_S)}{r.choice(ZH_V)}{r.choice(ZH_T)}。" for _ in range(n_zh * 3)}
    en = sorted(en); zh = sorted(zh); r.shuffle(en); r.shuffle(zh)
    out = []
    for i, t in enumerate(en[:n_en]): out.append((t, "English", ["Ryan", "Aiden"][i % 2]))
    for i, t in enumerate(zh[:n_zh]): out.append((t, "Chinese", ["Vivian", "Serena"][i % 2]))
    return out
