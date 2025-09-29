import re
import unicodedata
from typing import List, Tuple
import pandas as pd
import csv
import io
from sklearn.model_selection import train_test_split


STOPWORDS_PT = {
    # artigos, preposições, conjunções, pronomes, adv. comuns
    "o","a","os","as","um","uma","uns","umas","de","do","da","dos","das","em","no","na","nos","nas",
    "por","para","com","sem","sobre","entre","até","após","antes","contra","perante","desde",
    "e","ou","mas","se","que","porque","quando","onde","como","quanto",
    "eu","tu","você","voce","ele","ela","nós","nos","nosso","nossa","nossos","nossas","meu","minha","meus","minhas",
    "teu","tua","seu","sua","seus","suas","eles","elas","vocês","voces",
    "isso","isto","aquilo","aquele","aquela","aqueles","aquelas","este","esta","estes","estas","mesmo","mesma",
    "também","tambem","assim","então","entao","pois","logo","ainda","já","ja","só","so","tão","tanto","muito","muita","muitos","muitas",
    "cada","todo","toda","todos","todas","nada","nenhum","nenhuma","algum","alguma","alguns","algumas",
    "ser","estar","ter","haver","ir","vir","dar","fazer","ficar","poder","dever","precisar",
    "é","era","eram","foi","foram","são","será","serão","seriam","está","estao","estava","estavam","estive","estiveram",
    "tem","têm","tinha","tinham","teve","tiveram",
    "aqui","ali","lá","la","dentro","fora","hoje","ontem","amanhã","amanha","sempre","nunca","já","ja",
    "ok","tá","ta","né","ne","pra","pro","num","numa","dum","duma",
}

STOPWORDS_EN = {
    "the","a","an","in","on","at","by","for","to","from","with","of","as","about","into","over","after","before","between",
    "and","or","but","if","when","while","so","because","than","then","that","this","these","those","there","here",
    "i","you","he","she","we","they","me","him","her","us","them","my","your","his","her","our","their",
    "mine","yours","hers","ours","theirs","it","its","itself","be","is","are","was","were","been","being",
    "do","does","did","done","doing","have","has","had","having","can","could","should","would","may","might","must","will","shall",
    "very","also","just","not","no","yes","too","only","own","same","such","than","rather","quite","enough","ever","never",
    "here","there","where","why","how","what","which","who","whom","whose","again","further","once",
}

STOPWORDS = STOPWORDS_PT | STOPWORDS_EN


URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b\S+@\S+\.\S+\b")
HANDLE_RE = re.compile(r"[@#]\w+")
NUM_RE = re.compile(r"\b\d+([.,]\d+)*\b")

def remove_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if unicodedata.category(ch) != "Mn"
    )

def clean_text(text: str) -> str:
    """
    - Lowercase
    - Remove URLs, emails, @mentions, #hashtags
    - Remove números
    - Remover pontuação/esp. (mantém letras e espaços)
    - Remove acentos
    - Espaços extras
    """
    if not isinstance(text, str):
        text = str(text)

    t = text.lower()
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = HANDLE_RE.sub(" ", t)
    t = NUM_RE.sub(" ", t)
    # remove tudo que não é letra ou espaço
    t = re.sub(r"[^a-zA-Zá-úÁ-Úà-ùÀ-Ùâ-ûÂ-Ûã-õÃ-ÕçÇ\s]", " ", t)
    # normaliza acentos (opcional: remova se preferir manter)
    t = remove_accents(t)
    # colapsa espaços
    t = re.sub(r"\s+", " ", t).strip()
    return t

def tokenize(text: str) -> List[str]:
    """
    Tokenização simples por espaços, removendo stopwords e tokens curtos.
    Ex.: "O produto é excelente" -> ["produto", "excelente"]
    """
    tokens = text.split()
    # remove stopwords e tokens de 1 caractere
    tokens = [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]
    return tokens


def build_dataset(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label"
) -> pd.DataFrame:
    # normaliza labels
    df = df.copy()
    df[label_col] = (
        df[label_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"positiva":"positiva", "negativa":"negativa", "neutra":"neutra"})
    )
    if df[label_col].isna().any():
        raise ValueError("Há rótulos fora de {positiva, negativa, neutra}.")

    # limpeza e tokens
    df["text_clean"] = df[text_col].apply(clean_text)
    df["tokens"] = df["text_clean"].apply(tokenize)

    # remove linhas vazias após limpeza/tokenização
    df = df[df["tokens"].map(len) > 0].reset_index(drop=True)
    return df

def stratified_holdout(
    df: pd.DataFrame,
    label_col: str = "label",
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[label_col]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

def show_counts(nome, df):
    vc = df["label"].value_counts()
    neutras = int(vc.get("neutra", 0))
    positivas = int(vc.get("positiva", 0))
    negativas = int(vc.get("negativa", 0))
    total = neutras + positivas + negativas
    print(f"{nome}:")
    print(f"neutras: {neutras}")
    print(f"positivas: {positivas}")
    print(f"negativas: {negativas}")
    print(f"total: {total}\n")

def load_csv_smart(csv_path: str) -> pd.DataFrame:
    """
    Lê CSV com separador desconhecido (',' ou ';'), lida com UTF-8 e UTF-8-BOM,
    e normaliza o cabeçalho para ['text','label'].
    """
    # 1) tente detecção automática do separador
    try:
        df = pd.read_csv(
            csv_path,
            sep=None,             
            engine="python",       
            encoding="utf-8-sig", 
            quoting=csv.QUOTE_MINIMAL
        )
    except Exception:

        df = pd.read_csv(
            csv_path,
            sep=";",
            encoding="utf-8-sig",
            quoting=csv.QUOTE_MINIMAL,
            engine="python"
        )

    cols = [c.strip().strip('"').strip("'") for c in df.columns]
    if len(cols) == 1 and (";" in cols[0] or "," in cols[0]):
        raw = open(csv_path, "r", encoding="utf-8-sig").read()
        try:
            df = pd.read_csv(io.StringIO(raw), sep=";", engine="python", quoting=csv.QUOTE_MINIMAL)
        except Exception:
            df = pd.read_csv(io.StringIO(raw), sep=",", engine="python", quoting=csv.QUOTE_MINIMAL)
        cols = [c.strip().strip('"').strip("'") for c in df.columns]

    # Ajusta nomes finais
    rename_map = {}
    for c in cols:
        lc = c.lower()
        if lc.replace('"','').replace("'","") in ("text;label", "text,label"):
            pass
    for i, c in enumerate(df.columns):
        k = c.strip().strip('"').strip("'").lower()
        if k in ("text", "texto"):
            rename_map[c] = "text"
        elif k in ("label", "rotulo", "classe"):
            rename_map[c] = "label"
        elif k in ("text;label", "text,label"):
            pass
    df = df.rename(columns=rename_map)

 
    if not {"text", "label"}.issubset(df.columns) and df.shape[1] == 1:
        one_col = df.columns[0]
        if ";" in one_col:
            df = df[one_col].str.split(";", n=1, expand=True)
            df.columns = ["text", "label"]
        elif "," in one_col:
            df = df[one_col].str.split(",", n=1, expand=True)
            df.columns = ["text", "label"]

   
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("O CSV deve conter colunas: text, label (separadas por ',' ou ';').")

    # Limpa aspas residuais e espaços
    df["text"] = df["text"].astype(str).str.strip().str.strip('"').str.strip("'")
    df["label"] = df["label"].astype(str).str.strip().str.strip('"').str.strip("'")

    return df

if __name__ == "__main__":

    df_raw = load_csv_smart("./base.csv")
    df_clean = build_dataset(df_raw, text_col="text", label_col="label")

    for i, row in df_clean.iterrows():
        print(row["tokens"])

    # Limpeza + tokenização
    df_clean = build_dataset(df_raw, text_col="text", label_col="label")

    # Holdout estratificado
    train_df, test_df = stratified_holdout(df_clean, label_col="label", test_size=0.2, random_state=42)
    show_counts("Train", train_df)
    show_counts("Test", test_df)
    print("Distribuição de rótulos (train):")
    print(train_df["label"].value_counts(normalize=True).round(3), end="\n\n")

    print("Distribuição de rótulos (test):")
    print(test_df["label"].value_counts(normalize=True).round(3), end="\n\n")
    def export_tokens_csv(df, path):
        out = df[["tokens", "label"]].copy()
        out["tokens"] = out["tokens"].apply(lambda xs: " ".join(xs))
        out.to_csv(path, index=False, sep=";", encoding="utf-8-sig")

    export_tokens_csv(df_clean, "./tokens_labels_full.csv") 
    export_tokens_csv(train_df, "./tokens_labels_train.csv")
    export_tokens_csv(test_df, "./tokens_labels_test.csv")
