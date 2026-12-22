(function (global) {
  'use strict';

  const MiniLLM = (global.MiniLLM = global.MiniLLM || {});

  const EXPERIMENTS = [
    {
      id: 'exp-step0-uniform',
      number: 1,
      title: '未训练时为什么像瞎蒙？',
      principleTag: '根原理 1 · 语言建模与交叉熵起点',
      questionPrompt: '刚随机初始化（Step 0）还没训练时，给它「床前明月」，你猜下一字概率分布会长什么样？初始 Loss 大约是多少？',
      predictionOptions: [
        '模型天然知道「光」概率最高',
        '所有字概率几乎平分（都很低），Loss 约等于 ln(词表大小)',
        'Loss 一开始就是 0'
      ],
      configPreset: {
        datasetId: 'poems',
        dModel: 24,
        nHeads: 4,
        nLayers: 2,
        usePosEmb: true,
        useCausalMask: true,
        useResidual: true,
        targetSteps: 0,
        inspectPrompt: '床前明月',
        temperature: 1.0,
        topK: 8
      },
      whatToLookFor: '载入后切到「透视」看第 ④ 站下一字概率，再回到「训练」点一次「快进 200 步」对比变化！',
      explanation: '刚初始化的权重都是接近 0 的随机数，词表里 V≈160 个字打分差不多，所以每个字的概率大约是 1/V（不到 1%），交叉熵损失正好等于 -ln(1/V) = ln(V) ≈ 5.1。所谓“训练”，就是用真实文本一次次把正确答案的概率从 1% 抬升到 90%+。'
    },
    {
      id: 'exp-temperature',
      number: 2,
      title: 'Temperature 温度旋钮怎么控制“死板 vs 创意”？',
      principleTag: '根原理 5 · Softmax 与采样温度',
      questionPrompt: '同一个训练好的模型，不重新训练，只是把 Temperature 从 0.2 拉高到 1.6，候选字概率条会发生什么变化？',
      predictionOptions: [
        '高温度会让第 1 名概率更接近 100%，回答更死板',
        '高温度会把差距拉平、冷门字也有机会被抽中；低温度让第 1 名一骑绝尘',
        '温度只会改变生成速度，不改变概率'
      ],
      configPreset: {
        datasetId: 'poems',
        dModel: 24,
        nHeads: 4,
        nLayers: 2,
        usePosEmb: true,
        useCausalMask: true,
        useResidual: true,
        targetSteps: 220,
        inspectPrompt: '床前明月',
        temperature: 0.25,
        topK: 8
      },
      whatToLookFor: '等快进完 220 步后，在「透视」第 ④ 站左右来回拖动 Temperature 滑块，肉眼观察柱状图瞬间变尖或变平！',
      explanation: 'Softmax 之前会把所有打分除以 T：T 很小（如 0.2）时，原本只差 1 分的两个字会变成差 5 分，指数放大后第 1 名几乎垄断 100% 概率；T 很大（如 1.6）时，分数差距被缩小，分布趋于平缓，模型就会“冒险”选出更有新意但也更容易跑偏的字。'
    },
    {
      id: 'exp-no-pos',
      number: 3,
      title: '拆掉位置编码：模型会变成“字序盲”吗？',
      principleTag: '根原理 2 · Token 向量 + 位置编码',
      questionPrompt: '如果把「位置编码 (Pos Emb)」关掉重新训练，输入「小猫在院」，注意力还能准确分清字谁在前、谁在后吗？',
      predictionOptions: [
        '完全没影响，注意力天生知道顺序',
        '失去位置坐标后，模型更难定位第几个字该出标点或长距离结构，Loss 收敛变慢且易乱序',
        '模型会直接报错无法运行'
      ],
      configPreset: {
        datasetId: 'animals',
        dModel: 24,
        nHeads: 4,
        nLayers: 2,
        usePosEmb: false,
        useCausalMask: true,
        useResidual: true,
        targetSteps: 180,
        inspectPrompt: '小猫在院',
        temperature: 0.8,
        topK: 8
      },
      whatToLookFor: '载入后在「透视」第 ① 站看“位置向量”已全部归零，再对比开启位置编码时同样 180 步的 Loss 与生成质量。',
      explanation: '自注意力本质是对集合做两两匹配（点积），本身不区分顺序（只在因果掩码下隐式知道“前面有几个字”）。加上位置编码后，每个字才拥有明确的“座位号”，模型才能精准学会五言诗第 5 字后打逗号、以及句子主谓宾位置。'
    },
    {
      id: 'exp-attention-heads',
      number: 4,
      title: '偷窥多头注意力的“眼神”：它到底在看谁？',
      principleTag: '根原理 3 · 多头自注意力 (Q/K/V)',
      questionPrompt: '在《小动物日常故事》训练好后，给它「小猫在院子里晒太阳，喵」，最后那个「喵」最可能回头死死盯住前面哪个字？',
      predictionOptions: [
        '只看紧挨着它的逗号「，」',
        '不同 Head 分工不同：有的头盯着前一个字，有的头跨过十几个字直接连回「猫」或「院」',
        '所有字权重永远完全平均'
      ],
      configPreset: {
        datasetId: 'animals',
        dModel: 24,
        nHeads: 4,
        nLayers: 2,
        usePosEmb: true,
        useCausalMask: true,
        useResidual: true,
        targetSteps: 220,
        inspectPrompt: '小猫在院子里晒太阳，喵',
        temperature: 0.7,
        topK: 8
      },
      whatToLookFor: '训练完切到「透视」第 ② 站，点选最后一个字「喵」，轮流切换 Layer 1/2 和 Head 1~4，观察弧线如何跨越整句话连回前面！',
      explanation: '这就是 Transformer 击败老式 RNN 的绝招：不管「猫」和「喵」之间隔了多少个字，自注意力用一步 Q·K 点积就能直接拉一条信息高速公路；而“多头”让模型同时拥有多双眼睛——有的头看相邻搭配，有的头盯标点，有的头做长距离语义指代。'
    },
    {
      id: 'exp-no-causal-mask',
      number: 5,
      title: '关掉因果掩码：最经典的“作弊 Loss 陷阱”',
      principleTag: '根原理 3 · 为什么绝不许偷看未来',
      questionPrompt: '如果关掉「因果掩码 (Causal Mask)」进行训练，训练 Loss 和实际生成效果会怎样？',
      predictionOptions: [
        '训练 Loss 会掉得极低（几乎为 0），但真让它续写时反而胡言乱语！',
        '训练 Loss 降不下来，但生成效果更好',
        '训练和生成都会变得更聪明'
      ],
      configPreset: {
        datasetId: 'animals',
        dModel: 24,
        nHeads: 4,
        nLayers: 2,
        usePosEmb: true,
        useCausalMask: false,
        useResidual: true,
        targetSteps: 160,
        inspectPrompt: '小猫在院子里晒太阳',
        temperature: 0.8,
        topK: 8
      },
      whatToLookFor: '观察 Loss 暴跌到近乎 0.05 的“假学霸”表现，再去「透视」切到矩阵热力图看右上角亮起来（偷看未来！），最后去「生成」测试续写！',
      explanation: '训练时模型需要用第 t 位预测第 t+1 位的字。关掉因果掩码后，第 t 位的注意力直接往右瞄一眼第 t+1 位，把答案抄过来交卷，Loss 瞬间暴跌！可真到了自回归生成阶段，未来还没写出来根本没法抄，这个“靠作弊考 100 分的模型”瞬间原形毕露。'
    },
    {
      id: 'exp-custom-text',
      number: 6,
      title: '10 秒驯化：喂它你的专属文字',
      principleTag: '根原理 6 · 权重即压缩后的语料记忆',
      questionPrompt: '如果把语料换成你自己写的几句口头禅、歌词或顺口溜（≥ 30 字），这个 2 万参数的小模型需要联网吗？',
      predictionOptions: [
        '需要连云端大模型才能记住新文本',
        '完全不需要联网！它只靠本地几百步梯度下降，就能把你的文字规律“刻”进这 2 万个浮点数里',
        '自定义中文必须重新写代码才能训练'
      ],
      configPreset: {
        datasetId: 'custom',
        dModel: 24,
        nHeads: 4,
        nLayers: 2,
        usePosEmb: true,
        useCausalMask: true,
        useResidual: true,
        targetSteps: 0,
        inspectPrompt: '',
        temperature: 0.8,
        topK: 8
      },
      whatToLookFor: '载入后会自动切到「自定义文本」输入框，粘贴几段重复有规律的短句（建议 100~500 字），点「快进 200 步」，再去「生成」输入开头试试！',
      explanation: '大语言模型并不是一个“查数据库”的程序——训练完成后，原始文本会被丢掉，留下的只有一堆被梯度微调过的权重矩阵。所谓“记住风格和知识”，本质上是把训练语料的统计规律压缩进了神经网络的参数里。'
    }
  ];

  const CODE_MAP = [
    {
      stationIndex: 1,
      title: '站 ① 分词与词向量 + 位置编码',
      plainSummary: '把字符转整数 ID，再从两张表里各查出一个 D 维向量相加（语义 + 顺序）。',
      pythonFile: 'python/mini_gpt.py',
      functionName: 'CharTokenizer',
      snippet: `class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(self.chars)}

# MiniGPT.forward 内部：
h = self.tok_emb(idx)               # [B, T, D] 查词向量表
if self.use_pos_emb:
    pos = torch.arange(T)
    h = h + self.pos_emb(pos)       # 加上位置向量，记住先后顺序`
    },
    {
      stationIndex: 2,
      title: '站 ② 因果多头自注意力 (Q / K / V)',
      plainSummary: 'Q·K^T 算两两相关性，下三角掩码遮住未来，Softmax 变权重后加权搬运 V。',
      pythonFile: 'python/mini_gpt.py',
      functionName: 'CausalSelfAttention',
      snippet: `q = self.wq(x).view(B, T, H, hd).transpose(1, 2)
k = self.wk(x).view(B, T, H, hd).transpose(1, 2)
v = self.wv(x).view(B, T, H, hd).transpose(1, 2)

scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
if self.use_causal_mask:
    scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
weights = F.softmax(scores, dim=-1)
ctx = (weights @ v).transpose(1, 2).contiguous().view(B, T, D)`
    },
    {
      stationIndex: 3,
      title: '站 ③ 前馈网络 (MLP) + 残差 + 归一化',
      plainSummary: '先 LayerNorm 稳定数值，Attention 跨字搬运，MLP 4 倍升维加工，残差保底不丢原信息。',
      pythonFile: 'python/mini_gpt.py',
      functionName: 'Block',
      snippet: `class MLP(nn.Module):
    def forward(self, x):
        return self.wfc2(F.gelu(self.wfc1(x), approximate="tanh"))

class Block(nn.Module):
    def forward(self, x):
        attn_out = self.attn(self.ln1(x))
        x = (x + attn_out) if self.use_residual else attn_out
        mlp_out = self.mlp(self.ln2(x))
        x = (x + mlp_out) if self.use_residual else mlp_out
        return x`
    },
    {
      stationIndex: 4,
      title: '站 ④ 投影打分与温度/Top-K 采样',
      plainSummary: '把最后一个字的向量映射到词表大小 V 个分数，除以温度 T 做 Softmax 后按概率抽签。',
      pythonFile: 'python/mini_gpt.py',
      functionName: 'generate',
      snippet: `logits, _ = self(idx[:, -self.block_size:])
last_logits = logits[:, -1, :] / max(temperature, 0.05)
if 0 < top_k < self.vocab_size:
    v, _ = torch.topk(last_logits, top_k)
    last_logits = last_logits.masked_fill(last_logits < v[:, [-1]], float("-inf"))
probs = F.softmax(last_logits, dim=-1)
next_id = torch.multinomial(probs, num_samples=1)`
    },
    {
      stationIndex: 5,
      title: '站 ⑤ 交叉熵损失与 Adam 训练循环',
      plainSummary: '把输入右移一位作为标准答案，算猜错程度 Loss，反向求梯度并裁剪后更新全部权重。',
      pythonFile: 'python/mini_gpt.py',
      functionName: 'MiniGPT',
      snippet: `logits = self.lm_head(self.ln_f(h))
loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))

optimizer.zero_grad()
loss.backward()                                         # 链式法则自动求梯度
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # 防止梯度爆炸
optimizer.step()                                        # Adam 朝降 Loss 方向更新`
    },
    {
      stationIndex: 6,
      title: '番外：拆开 loss.backward() 黑盒',
      plainSummary: '几十行纯 Python 展示链式法则：先拓扑排序，再从 Loss=1.0 逆序逐节点乘上局部导数。',
      pythonFile: 'python/micro_autograd.py',
      functionName: 'Value',
      snippet: `def backward(self):
    topo, visited = [], set()
    def build(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev: build(child)
            topo.append(v)
    build(self)
    self.grad = 1.0
    for node in reversed(topo):
        node._backward()   # 每个节点按局部求导公式把梯度传给上游`
    }
  ];

  MiniLLM.Labs = {
    EXPERIMENTS,
    CODE_MAP
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { Labs: MiniLLM.Labs };
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
