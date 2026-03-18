from pipeline.batch_generator import generate_batch, render_best
from pipeline.config import BATCH_SIZE, KEEP_TOP_K

def main():
    puzzles = generate_batch(BATCH_SIZE)

    print("Generated puzzles:", len(puzzles))

    render_best(puzzles, KEEP_TOP_K)

if __name__ == "__main__":
    main()


