# compute_stats.py
from transformers import T5TokenizerFast
from statistics import mean

DATA_DIR = "data"


def load_lines(path):
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]


def get_token_stats(lines, tokenizer):
    lengths = []
    vocab = set()

    for line in lines:
        encoded = tokenizer(line, add_special_tokens=True)
        ids = encoded["input_ids"]
        lengths.append(len(ids))
        vocab.update(ids)

    return {
        "num_examples": len(lines),
        "mean_length": mean(lengths),
        "vocab_size": len(vocab),
    }


# ========= 这里是你「预处理之后」的版本，可以按自己后面训练时的做法改 =========
def preprocess_nl(line: str) -> str:
    """
    Q4 Table 2: 这里应该模仿你真正喂给 T5 的 input 形式。
    比如如果你训练时用了前缀：
        "translate English to SQL: " + nl
    就把下面改成那样。

    现在先当作“没做额外处理”，方便你把 Q4 跑通：
    """
    return line  # TODO: 以后如果你加 prompt / lower() 再改这里


def preprocess_sql(line: str) -> str:
    """
    SQL 的 preprocessing（如果有的话），比如：
      - line = line.strip().rstrip(";").lower()
    目前先不做额外处理。
    """
    return line  # TODO: 以后如果你改 SQL 形式，再改这里


def compute_before_preprocessing(tokenizer):
    # 读原始数据
    train_nl = load_lines(f"{DATA_DIR}/train.nl")
    dev_nl = load_lines(f"{DATA_DIR}/dev.nl")
    train_sql = load_lines(f"{DATA_DIR}/train.sql")
    dev_sql = load_lines(f"{DATA_DIR}/dev.sql")

    # 统计
    train_nl_stats = get_token_stats(train_nl, tokenizer)
    dev_nl_stats = get_token_stats(dev_nl, tokenizer)
    train_sql_stats = get_token_stats(train_sql, tokenizer)
    dev_sql_stats = get_token_stats(dev_sql, tokenizer)

    print("=== Table 1: BEFORE preprocessing ===")
    print("Number of examples:")
    print(f"  Train: {train_nl_stats['num_examples']} (NL) / {train_sql_stats['num_examples']} (SQL)")
    print(f"  Dev  : {dev_nl_stats['num_examples']} (NL) / {dev_sql_stats['num_examples']} (SQL)")
    print()

    print("Mean sentence length (natural language, in tokens):")
    print(f"  Train: {train_nl_stats['mean_length']:.2f}")
    print(f"  Dev  : {dev_nl_stats['mean_length']:.2f}")
    print()

    print("Mean SQL query length (in tokens):")
    print(f"  Train: {train_sql_stats['mean_length']:.2f}")
    print(f"  Dev  : {dev_sql_stats['mean_length']:.2f}")
    print()

    print("Vocabulary size (natural language):")
    print(f"  Train: {train_nl_stats['vocab_size']}")
    print(f"  Dev  : {dev_nl_stats['vocab_size']}")
    print()

    print("Vocabulary size (SQL):")
    print(f"  Train: {train_sql_stats['vocab_size']}")
    print(f"  Dev  : {dev_sql_stats['vocab_size']}")
    print()


def compute_after_preprocessing(tokenizer):
    # 应用「预处理」后的数据
    train_nl = [preprocess_nl(l) for l in load_lines(f"{DATA_DIR}/train.nl")]
    dev_nl = [preprocess_nl(l) for l in load_lines(f"{DATA_DIR}/dev.nl")]
    train_sql = [preprocess_sql(l) for l in load_lines(f"{DATA_DIR}/train.sql")]
    dev_sql = [preprocess_sql(l) for l in load_lines(f"{DATA_DIR}/dev.sql")]

    train_nl_stats = get_token_stats(train_nl, tokenizer)
    dev_nl_stats = get_token_stats(dev_nl, tokenizer)
    train_sql_stats = get_token_stats(train_sql, tokenizer)
    dev_sql_stats = get_token_stats(dev_sql, tokenizer)

    print("=== Table 2: AFTER preprocessing ===")
    print("Model name: t5-small")  # 这一行可以写进报告
    print()

    print("Mean sentence length (natural language, in tokens):")
    print(f"  Train: {train_nl_stats['mean_length']:.2f}")
    print(f"  Dev  : {dev_nl_stats['mean_length']:.2f}")
    print()

    print("Mean SQL query length (in tokens):")
    print(f"  Train: {train_sql_stats['mean_length']:.2f}")
    print(f"  Dev  : {dev_sql_stats['mean_length']:.2f}")
    print()

    print("Vocabulary size (natural language):")
    print(f"  Train: {train_nl_stats['vocab_size']}")
    print(f"  Dev  : {dev_nl_stats['vocab_size']}")
    print()

    print("Vocabulary size (SQL):")
    print(f"  Train: {train_sql_stats['vocab_size']}")
    print(f"  Dev  : {dev_sql_stats['vocab_size']}")
    print()


def main():
    print(">>> Loading tokenizer (t5-small)...")
    tokenizer = T5TokenizerFast.from_pretrained("t5-small")

    # Table 1
    compute_before_preprocessing(tokenizer)

    # Table 2
    compute_after_preprocessing(tokenizer)


if __name__ == "__main__":
    main()
