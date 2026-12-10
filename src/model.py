"""
GPT 모델 구성 요소.  (교재 4장)

[학생 구현] LayerNorm.forward, FeedForward.__init__, TransformerBlock.forward,
            GPTModel.forward, generate_text_simple
[제공]     GELU, LayerNorm·TransformerBlock·GPTModel의 __init__

속성 이름은 교재와 같습니다.
  LayerNorm: scale, shift / TransformerBlock: att, ff, norm1, norm2, drop_shortcut
  GPTModel: tok_emb, pos_emb, drop_emb, trf_blocks, final_norm, out_head
finetune.py와 테스트가 이 이름으로 접근하니 바꾸지 마세요.
"""
import torch
import torch.nn as nn

try:
    from .attention import MultiHeadAttention
except ImportError:
    from attention import MultiHeadAttention


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        """
        TODO (3줄): 마지막 차원(feature)의 평균과 분산으로 정규화한 뒤 scale/shift를 적용합니다.

            out = scale * (x - mean) / sqrt(var + eps) + shift

        주의:
        - batch 차원이 아니라 **마지막 차원**을 정규화합니다. dim=-1, keepdim=True
        - 분산은 unbiased=False (편향 분산)를 씁니다. nn.LayerNorm과 수치를 맞추기 위함입니다.
        - `return x`로 두면 shape 테스트는 통과하지만 평균/표준편차 테스트에서 잡힙니다.
        """
        # 입력 벡터의 평균값 구하기
        mean = x.mean(dim=-1, keepdim=True)
        # 입력 벡터의 분산값 구하기
        var = x.var(dim=-1, keepdim=True, unbiased=False) # "dim=-1" x의 shape의 마지막 차원(dimension) 의미 / "keepdim"은 연산 후 축을 유지한다는 의미 / "unbiased=False" 분산 계산 시 원소 개수 N으로 나눈다, "unbiased=True" 분산 계산 시 N-1로 나눈다.
        x_norm = (x-mean)/torch.sqrt(var+self.eps)
        # 반환: 정규화된 입력 벡터 * scale한 입력 벡터 곱하고 shift한 입력 벡터 더한 값
        return x_norm*self.scale + self.shift
    
        raise NotImplementedError("LayerNorm.forward를 구현하세요.")


class GELU(nn.Module):
    """[제공] 교재 4.3의 tanh 근사 GELU. ReLU와 달리 음수 입력에도 작은 기울기가 남습니다."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # TODO (약 5줄): self.layers를 nn.Sequential로 정의합니다.
        #
        #     (..., emb_dim) -> Linear -> (..., 4 * emb_dim) -> GELU -> Linear -> (..., emb_dim)
        #
        # 각 token 벡터를 독립적으로 4배 크기로 확장하고, 비선형 변환한 뒤, 원래 크기로 줄입니다.
        # 활성화 함수를 빼면 두 Linear가 하나의 선형 변환이 되어 비선형성 테스트에서 잡힙니다.
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4*cfg["emb_dim"]), 
            GELU(), 
            nn.Linear(4*cfg["emb_dim"], cfg["emb_dim"])
        )
        # raise NotImplementedError("FeedForward.__init__에서 self.layers를 정의하세요.")

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"],
            context_length=cfg["context_length"], num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        """
        TODO (약 8줄): pre-LN + shortcut(residual) 구조입니다.

            attention 경로:  norm1 -> att -> drop_shortcut -> 입력을 더함
            FFN 경로:        norm2 -> ff  -> drop_shortcut -> 입력을 더함

        각 경로에 들어가기 직전의 x를 shortcut으로 보관했다가 마지막에 더합니다.
        shortcut을 빼도 shape 테스트는 통과하지만 residual 테스트에서 잡힙니다.
        """
        # 1) 층 정규화 -> 멀티 헤드 어텐션 적용 -> Dropout -> Shortcut 연산
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        # 2) 층 정규화 -> Feed Forward Network 적용 -> Dropout -> Shortcut 연산
        shortcut = x 
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x
        # raise NotImplementedError("TransformerBlock.forward를 구현하세요.")


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) # Vocabulary의 각 토큰을 emb_dim개의 Feature로 표현하기 위한 학습 가능한 Token Embedding Table 생성
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # cfg에 설정되어 있는 context_length길이만큼만 위치 행과 emb_dim feature수만큼 벡터화하여 위치 임베딩 table 생성
        self.drop_emb = nn.Dropout(cfg["drop_rate"]) # 학습 시 입력 Tensor의 일부 원소를 확률적으로 비활성화하는 Dropout 모듈 생성
        self.trf_blocks = nn.Sequential( # n_layers만큼 독립적인 TransformerBlock 객체를 생성하고 순차적으로 연결
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"]) # 모든 TransformerBlock을 거친 토큰 표현을 Output Head에 전달하기 전 정규화
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False) # 각 토큰의 문맥 표현을 Vocabulary Size만큼의 예측 점수(Logits)로 변환하는 Linear 모듈 생성

    def forward(self, in_idx):
        """
        TODO (약 7줄): token ID에서 logits까지 계산합니다.

            in_idx (B, T)
            -> token embedding (B, T, C) + position embedding (T, C)   브로드캐스팅으로 더함
            -> drop_emb -> trf_blocks -> final_norm
            -> out_head -> logits (B, T, vocab_size)

        - 위치 인덱스는 0..T-1입니다. 입력과 같은 device에 만들어야 GPU에서 오류가 나지 않습니다.
        - logits는 softmax 전 점수입니다. loss는 train.py의 calc_loss_batch에서 계산합니다.
        """
        batch_size, seq_len = in_idx.shape # 입력 Tensor에서 배치 크기와 실제 입력 시퀀스의 토큰 개수 추출
        tok_embeds = self.tok_emb(in_idx) # 입력 시퀀스의 토큰을 임베딩하여 벡터화한 행렬 Table로 변환

        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device)) # 입력 시퀀스의 seq_len만큼 위치값을 임베딩하여 벡터화한 행렬 Table로 변환
        x = tok_embeds + pos_embeds # 토큰 벡터 + 위치 벡터값을 연산하여 합침
        x = self.drop_emb(x) # dropout작업으로 과적합 방지
        x = self.trf_blocks(x) # Transformerblock으로 x값 넘긴다 (층만큼 반복)
        x = self.final_norm(x) # 최종 정규화
        logits = self.out_head(x) # 각 입력 위치에서 다음 토큰 후보 전체에 대한 예측 점수 계산 (B, T, V)

        return logits
        raise NotImplementedError("GPTModel.forward를 구현하세요.")
    


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    TODO (약 7줄): greedy 방식으로 max_new_tokens개를 이어 붙입니다.  (교재 4.7)

    max_new_tokens번 반복하면서:
      1) idx의 뒤쪽 context_size개만 잘라 model에 넣는다   (context window 초과 방지)
      2) 마지막 위치의 logits만 꺼낸다
      3) 가장 점수가 높은 token 하나를 고른다              (B, 1) 모양 유지
      4) idx 뒤에 이어 붙인다

    Args:    idx (B, T)
    Returns: (B, T + max_new_tokens)

    생성 중에는 gradient가 필요 없으므로 torch.no_grad()로 감쌉니다.
    temperature/top-k를 붙인 확장판은 train.py의 generate()로 제공됩니다.
    """
    # 생성할 토큰 개수(max_new_tokens)만큼 순회
    for _ in range(max_new_tokens):
        # 현재 입력이 모델의 최대 문맥 길이를 초과하면 가장 최근 토큰만 가져온다.
        idx_cond = idx[:, -context_size:]
        with torch.no_grad(): # 추론 과정에서 불필요한 계산 그래프가 생성되지 않도록 하는 코드 / Dropout을 끄려면 별도로 model.eval() 호출
            logits = model(idx_cond) # 미니 GPT Model에 입력 
        logits = logits[:, -1, :] # 마지막 위치의 예측 점수만 가져온다
        probas = torch.softmax(logits, dim=-1) # 각 Batch의 마지막 토큰 위치에서 계산된 예측 점수를 확률 분포로 변환 probas.shape = (B, V)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True) # idx_next.shape = (B, 1)
        idx = torch.cat((idx, idx_next), dim=1) # 선택한 인덱스를 현재 시퀀스에 추가하므로 idx의 크기는 (B, num_tokens+1)
    return idx
    raise NotImplementedError("generate_text_simple을 구현하세요.")
