
from src.config import MODEL1_FILE
from src.train_layer import train_layer

def main():
    # Settlement / closure model
    train_layer(
        model_name="model1",
        out_file=MODEL1_FILE,
        model_type="logit"
    )

if __name__ == "__main__":
    main()