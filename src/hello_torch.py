import torch

def main():
    x = torch.randn(3, 3)
    w = torch.randn(3, 3)
    y = x @ w
    print("torch:", torch.__version__)
    print("cuda:", torch.cuda.is_available())
    print("y shape:", y.shape)

if __name__ == "__main__":
    main()
