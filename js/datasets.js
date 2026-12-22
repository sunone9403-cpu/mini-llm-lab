(function (global) {
  'use strict';

  const MiniLLM = (global.MiniLLM = global.MiniLLM || {});

  const DATASETS = {
    poems: {
      id: 'poems',
      name: '精选五言唐诗',
      badge: '16 首 · 格律明显',
      description: '16 首经典五言绝句。模型会先学会每 5 字加标点换行，再逐渐学会押韵与经典诗句搭配。',
      defaultPrompts: ['床前明月', '春眠不觉', '白日依山', '千山鸟飞'],
      text: [
        '床前明月光，',
        '疑是地上霜。',
        '举头望明月，',
        '低头思故乡。',
        '春眠不觉晓，',
        '处处闻啼鸟。',
        '夜来风雨声，',
        '花落知多少。',
        '白日依山尽，',
        '黄河入海流。',
        '欲穷千里目，',
        '更上一层楼。',
        '千山鸟飞绝，',
        '万径人踪灭。',
        '孤舟蓑笠翁，',
        '独钓寒江雪。',
        '空山不见人，',
        '但闻人语响。',
        '返景入深林，',
        '复照青苔上。',
        '红豆生南国，',
        '春来发几枝。',
        '愿君多采撷，',
        '此物最相思。',
        '锄禾日当午，',
        '汗滴禾下土。',
        '谁知盘中餐，',
        '粒粒皆辛苦。',
        '松下问童子，',
        '言师采药去。',
        '只在此山中，',
        '云深不知处。',
        '移舟泊烟渚，',
        '日暮客愁新。',
        '野旷天低树，',
        '江清月近人。',
        '独坐幽篁里，',
        '弹琴复长啸。',
        '深林人不知，',
        '明月来相照。',
        '众鸟高飞尽，',
        '孤云独去闲。',
        '相看两不厌，',
        '只有敬亭山。',
        '解落三秋叶，',
        '能开二月花。',
        '过江千尺浪，',
        '入竹万竿斜。',
        '远看山有色，',
        '近听水无声。',
        '春去花还在，',
        '人来鸟不惊。',
        '小时不识月，',
        '呼作白玉盘。',
        '又疑瑶台镜，',
        '飞在青云端。',
        '向晚意不适，',
        '驱车登古原。',
        '夕阳无限好，',
        '只是近黄昏。',
        '离离原上草，',
        '一岁一枯荣。',
        '野火烧不尽，',
        '春风吹又生。',
        ''
      ].join('\n')
    },

    animals: {
      id: 'animals',
      name: '小动物日常故事',
      badge: '词表小 · 3 秒收敛',
      description: '受控词表中文短句：猫/狗/兔/鸟各有专属地点与叫声，最容易在注意力图里看清“语义回头看”。',
      defaultPrompts: ['小猫在院', '小狗在草', '小兔在菜', '小鸟在树'],
      text: [
        '小猫在院子里晒太阳，喵喵叫着追蝴蝶。',
        '小狗在草地上奔跑，汪汪叫着接皮球。',
        '小兔在菜园里吃胡萝卜，轻轻蹦跳着。',
        '小鸟在树枝上唱歌，叽叽喳喳迎朝阳。',
        '清晨的小猫醒来了，在院子里伸懒腰，喵喵叫了一声。',
        '清晨的小狗醒来了，在草地上摇尾巴，汪汪叫了一声。',
        '清晨的小兔醒来了，在菜园里找胡萝卜，耳朵轻轻动。',
        '清晨的小鸟醒来了，在树枝上拍翅膀，叽叽喳喳唱起歌。',
        '午后的阳光暖洋洋，小猫趴在院子里打盹，喵喵轻声响。',
        '午后的微风轻轻吹，小狗在草地上追皮球，汪汪真开心。',
        '午后的菜园绿油油，小兔抱着大胡萝卜，安静慢慢吃。',
        '午后的大树影深深，小鸟落在树枝上休息，叽叽唱小曲。',
        '小猫看见院子里的蝴蝶，轻轻跳起，喵喵追过去。',
        '小狗看见草地上的皮球，飞快跑去，汪汪叼回来。',
        '小兔看见菜园里的胡萝卜，开心地跳过去，轻轻咬一口。',
        '小鸟看见树枝上的朝阳，张开翅膀，叽叽喳喳飞向天空。',
        '傍晚到了，小猫离开院子回到温暖的小窝，喵喵睡着了。',
        '傍晚到了，小狗离开草地回到温暖的小窝，汪汪睡着了。',
        '傍晚到了，小兔离开菜园回到温暖的小窝，轻轻睡着了。',
        '傍晚到了，小鸟飞回树枝上的小窝，安静睡着了。',
        ''
      ].join('\n')
    },

    english: {
      id: 'english',
      name: '极简英文短句',
      badge: '仅 29 字符 · 极速',
      description: '超小字母词表，便于对照英文 GPT 教程理解字符级预测与单词拼写规律。',
      defaultPrompts: ['the cat ', 'the dog ', 'the bird '],
      text: [
        'the cat sits on the warm mat and purrs softly.',
        'the dog runs on the green grass and barks loudly.',
        'the bird sings in the tall tree at dawn.',
        'the fish swims in the clear pond all day.',
        'a small cat chases a bright butterfly in the yard.',
        'a happy dog catches a red ball on the grass.',
        'a little bird flies from the tall tree to the sky.',
        'a silver fish jumps in the clear blue pond.',
        'in the morning the cat wakes up on the warm mat.',
        'in the morning the dog runs across the green grass.',
        'in the morning the bird sings a sweet song in the tree.',
        'in the morning the fish swims near the sunny pond.',
        'at night the cat sleeps on the soft warm mat.',
        'at night the dog sleeps near the quiet yard.',
        'at night the bird rests safely in the tall tree.',
        'at night the fish rests deep in the clear pond.',
        ''
      ].join('\n')
    }
  };

  MiniLLM.DATASETS = DATASETS;

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { DATASETS };
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
