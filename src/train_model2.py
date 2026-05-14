
from src.config import MODEL2_FILE
from src.train_layer import train_layer

def main():
    # Payment occurrence model
    train_layer(
        model_name="model2",
        out_file=MODEL2_FILE,
        model_type="logit"
    )

if __name__ == "__main__":
    main()
