from src.classifier import build_model

model = build_model()

model.summary()

print("Количество выходов:", model.output_shape[-1])