"""Small curated intonation bank: 20 frames per simulated reaction."""

REACTION_FRAMES = {
    "neutral": [
        "{fact}。", "嗯，{fact}。", "对，{fact}。", "是的，{fact}。",
        "好的，{fact}。", "我知道，{fact}。", "明白了，{fact}。",
        "可以理解为，{fact}。", "从这个设定看，{fact}。", "根据现有记录，{fact}。",
        "目前的回答是，{fact}。", "这个问题可以这样回答：{fact}。", "简单来说，{fact}。",
        "换句话说，{fact}。", "所以，{fact}。", "没错，{fact}。",
        "好的，答案是：{fact}。", "就当前资料来说，{fact}。", "嗯，答案是，{fact}。",
        "按现有信息，{fact}。",
    ],
    "joy": [
        "真好呀，{fact}！", "{fact}，真让人高兴！", "太好啦，{fact}！",
        "太棒了，{fact}！", "哇，{fact}，真让人开心！", "好呀，{fact}！",
        "{fact}，这真是个好消息！", "嘿嘿，{fact}！", "耶，{fact}！",
        "{fact}，我很喜欢这样的回答！", "真好，{fact}！", "这可太好啦，{fact}！",
        "{fact}，真让人觉得愉快！", "太开心啦，{fact}！", "哈哈，{fact}！",
        "{fact}，听起来真好！", "好极了，{fact}！", "真令人开心，{fact}！",
        "{fact}，这可真有趣！", "哇，太好啦，{fact}！",
    ],
    "surprise": [
        "哇，{fact}！", "哦？{fact}，真让人意外！", "哇塞，{fact}！",
        "咦，{fact}！", "啊，{fact}，真令人惊讶！", "原来如此，{fact}！",
        "真让人意外，{fact}！", "哦，原来是{fact}！", "呀，{fact}！",
        "真是新奇，{fact}！", "哇，竟然{fact}！", "有意思，{fact}！",
        "这个结果真特别，{fact}！", "哦呀，{fact}！", "这可真让人惊奇，{fact}！",
        "哎呀，{fact}！", "还挺意外的，{fact}！", "哇哦，{fact}！",
        "居然如此，{fact}！", "真稀奇，{fact}！",
    ],
    "fear": [
        "呀，{fact}，真有点可怕！", "啊，{fact}，听起来真吓人！", "哦，{fact}，真让人害怕！",
        "天哪，{fact}，太吓人了！", "哎呀，{fact}，让人有点紧张！", "这真可怕，{fact}！",
        "{fact}，听起来令人心惊！", "呀，{fact}，真让人发怵！", "啊呀，{fact}，太吓人了！",
        "{fact}，真让人感到恐惧！", "听上去真危险，{fact}！", "哇，{fact}，有些吓人！",
        "这让人有点紧张，{fact}！", "哎，{fact}，真让人担心！", "太可怕了，{fact}！",
        "{fact}，这可真吓人！", "呀，{fact}，听着就危险！", "啊，{fact}，真让人提心吊胆！",
        "这真令人恐惧，{fact}！", "哦，{fact}，感觉有点可怕！",
    ],
    "praise": [
        "太厉害了，{fact}！", "{fact}，真出色！", "哇，{fact}，真是太棒了！",
        "真棒，{fact}！", "{fact}，真让人佩服！", "太出色了，{fact}！",
        "哇塞，{fact}，真强！", "好厉害，{fact}！", "{fact}，这真精彩！",
        "真优秀，{fact}！", "{fact}，表现得太好了！", "太赞了，{fact}！",
        "这可真厉害，{fact}！", "{fact}，实在很出色！", "哇，{fact}，真让人赞叹！",
        "好极了，{fact}，真棒！", "{fact}，这能力真强！", "太精彩了，{fact}！",
        "真令人佩服，{fact}！", "{fact}，简直太棒了！",
    ],
    "disgust": [
        "咦，{fact}，真有点恶心！", "呃，{fact}，真让人反感！", "哎呀，{fact}，真让人反胃！",
        "太糟糕了，{fact}！", "啧，{fact}，真让人讨厌！", "厌恶，{fact}让我反感！",
        "{fact}，这真让人倒胃口！", "呃，{fact}，感觉有点恶心！", "真让人嫌弃，{fact}！",
        "{fact}，实在让人反感！", "唉，{fact}，真让人难受！", "太恶心了，{fact}！",
        "{fact}，这感觉真糟糕！", "啧，{fact}，让人很嫌弃！", "真讨厌，{fact}！",
        "{fact}，真让人反胃！", "呃，{fact}，太让人难受了！", "这可真恶心，{fact}！",
        "{fact}，令人十分反感！", "哎呀，{fact}，太倒胃口了！",
    ],
}

# Curated intensity subsets of the same twenty frames. Keeping indices rather
# than generating new wording makes the intensity decision fully inspectable.
REACTION_INTENSITY_VARIANTS = {
    "neutral": {
        "mild": tuple(range(20)),
        "moderate": tuple(range(20)),
        "strong": tuple(range(20)),
    },
    "joy": {
        "mild": (5, 7, 10, 12, 15, 18),
        "moderate": (0, 1, 6, 8, 9, 14, 17),
        "strong": (2, 3, 4, 11, 13, 16, 19),
    },
    "surprise": {
        "mild": (5, 8, 11, 13, 15, 16),
        "moderate": (0, 3, 9, 12, 17, 19),
        "strong": (1, 2, 4, 6, 7, 10, 14, 18),
    },
    "fear": {
        "mild": (4, 10, 12, 13, 19),
        "moderate": (0, 2, 6, 7, 9, 11, 15, 16),
        "strong": (1, 3, 5, 8, 14, 17, 18),
    },
    "praise": {
        "mild": (3, 8, 9, 13, 16),
        "moderate": (0, 1, 4, 7, 12, 18),
        "strong": (2, 5, 6, 10, 11, 14, 15, 17, 19),
    },
    "disgust": {
        "mild": (0, 7, 10, 12),
        "moderate": (1, 2, 4, 8, 9, 13, 14),
        "strong": (3, 5, 6, 11, 15, 16, 17, 18, 19),
    },
}

PREFERENCE_LIKE_FRAMES = [
    "喜欢！喜欢！我太喜欢{entity}了！", "当然喜欢，我觉得{entity}特别有趣！",
    "喜欢呀，{entity}看起来很可爱！", "我非常喜欢{entity}，它们真迷人！",
    "嗯，我很喜欢{entity}。", "太喜欢了，{entity}真让人开心！",
    "喜欢，{entity}给我的感觉特别好！", "我很乐意和{entity}待在一起！",
    "喜欢！{entity}真是太招人喜欢了！", "我对{entity}很有好感。",
    "喜欢呀，我觉得{entity}很有意思。", "我当然喜欢{entity}，它们很可爱！",
    "太棒啦，聊聊{entity}就让我很高兴！", "喜欢，{entity}给我一种亲切的感觉。",
    "我对{entity}的喜爱可不止一点点！", "喜欢！每次想到{entity}都很开心。",
    "嗯，{entity}挺讨我喜欢的。", "我特别喜欢{entity}，它们真的很迷人。",
    "喜欢呀，{entity}看着就让人心情愉悦。", "我对{entity}的感觉非常好，很喜欢！",
]

PREFERENCE_DISLIKE_FRAMES = [
    "可怕可怕！{entity}太恶心了。", "我不太喜欢{entity}，它们让我有点不舒服。",
    "呃，{entity}有点让人反感。", "我对{entity}有些厌恶，还是想保持距离。",
    "不太喜欢，{entity}让我心里发怵。", "可怕，{entity}实在让我喜欢不起来。",
    "我对{entity}没有好感，甚至有些讨厌。", "咦，{entity}看起来让我有点恶心。",
    "我受不了{entity}，还是换个话题吧。", "说起{entity}，我就有点倒胃口。",
    "我不喜欢{entity}，它们让我感觉很难受。", "哎呀，{entity}真让我有些害怕和反感。",
    "我对{entity}有点嫌弃，不太愿意接近。", "可怕可怕，{entity}让我太紧张了。",
    "我不想靠近{entity}，它们让我不安。", "说起来，{entity}确实让我有些反感。",
    "我对{entity}的印象不太好，喜欢不起来。", "呃，{entity}让我觉得很不舒服。",
    "我讨厌接近{entity}，那种感觉太糟糕了。", "不喜欢{entity}，它们让我有点害怕又厌恶。",
]
