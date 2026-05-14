
from src.config import MODEL3_FILE
from src.train_layer import train_layer

def main():
    # Incremental payment size (severity)
    # Model predicts log(size) → compatible with exp(log_mu) in simulation
    train_layer(
        model_name="model3",
        out_file=MODEL3_FILE,
        model_type="linlog"
    )

if __name__ == "__main__":
    main()
