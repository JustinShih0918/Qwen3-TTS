"""Copied verbatim from benchmarks/eval_quality.py (test sentences, speakers, seeds)."""
EN = [
    "She said she would be here by noon.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Please remember to bring your umbrella, because the forecast says it will rain all afternoon.",
    "Modern graphics processors contain thousands of small cores that work in parallel.",
    "I can't believe we finally finished the project after three long months of work.",
    "The museum opens at nine in the morning and closes at six in the evening.",
    "Could you tell me how to get to the nearest train station from here?",
    "Scientists discovered a new species of frog in the rainforests of South America.",
    "My grandmother taught me how to bake bread when I was only seven years old.",
    "The meeting has been moved to Thursday, so please update your calendars.",
    "Learning a new language takes patience, practice, and a little bit of courage.",
    "The concert was so loud that my ears were ringing for hours afterwards.",
]
ZH = [
    "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
    "今天的天气非常好，我们一起去公园散步吧。",
    "这家餐厅的牛肉面味道很好，价格也很便宜。",
    "请大家注意，下一站是台北车站，请准备下车。",
    "学习并行程序设计需要理解硬件的运作方式。",
    "他每天早上六点起床，先跑步半个小时再去上班。",
    "图书馆周末开放到晚上九点，欢迎大家前来借书。",
    "这个问题比我们想象中复杂，需要更多时间讨论。",
    "妈妈做的红烧肉是我从小到大最喜欢的一道菜。",
    "如果明天下雨，我们的户外活动就改到室内举行。",
    "科学家发现了一种新的方法，可以更快地分析数据。",
    "我们终于完成了这个项目，大家都辛苦了。",
]
SPEAKERS = {"English": ["Ryan", "Aiden"], "Chinese": ["Vivian", "Serena"]}
SEEDS = {"A": [11, 22], "B": [33, 44], "C": [55, 66]}


def test_set(texts_per_language=None):
    items = []
    for lang, texts in (("English", EN), ("Chinese", ZH)):
        for i, t in enumerate(texts[:texts_per_language]):
            for spk in SPEAKERS[lang]:
                items.append(dict(id=f"{lang[:2].lower()}{i:02d}_{spk.lower()}", text=t, lang=lang, spk=spk))
    return items


