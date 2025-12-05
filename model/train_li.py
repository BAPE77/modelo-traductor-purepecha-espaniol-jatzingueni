import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')  # mofo sin interfaz gráfica
import matplotlib.pyplot as plt

config = {
    "batch_size": 1,
    "num_epochs": 3,
    "lr": 10**-4,
    "seq_len": 50,
    "lang_src": "es",
    "lang_tgt": "tsz",
    "model_folder": "weights_light",
    "model_basename": "tmodel_light_",
    "preload": None,
    "tokenizer_file": "tokenizer_{0}.json",
    "experiment_name": "runs/tmodel_light",
    "d_model": 128
}

print("="*60)
print("ENTRENAMIENTO CON GRÁFICAS")
print("="*60)
print(f"Dataset: 50 muestras")
print(f"Épocas: {config['num_epochs']}")
print(f"Batch size: {config['batch_size']}")
print("="*60)

from datasets import load_dataset
print("\n[1/6] Cargando dataset...")
ds_raw = load_dataset('BAPE119/jatzingueni-purepecha-espaniol', split='train').select(range(50))
print(f"✓ {len(ds_raw)} muestras cargadas")

print("\n[2/6] Cargando tokenizers...")
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

def get_or_build_tokenizer_simple(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    
    if tokenizer_path.exists():
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        print(f"  Tokenizer {lang}: {tokenizer.get_vocab_size()} tokens")
        return tokenizer
    else:
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(
            special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], 
            min_frequency=1
        )
        
        def get_sentences():
            for item in ds:
                yield item['translation'][lang]
        
        tokenizer.train_from_iterator(get_sentences(), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
        print(f"  Tokenizer {lang} creado: {tokenizer.get_vocab_size()} tokens")
        return tokenizer

tokenizer_src = get_or_build_tokenizer_simple(config, ds_raw, config['lang_src'])
tokenizer_tgt = get_or_build_tokenizer_simple(config, ds_raw, config['lang_tgt'])



class SimpleDataset(Dataset):
    def __init__(self, ds, tokenizer_src, tokenizer_tgt, seq_len):
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.seq_len = seq_len
        self.sos = torch.tensor([tokenizer_src.token_to_id("[SOS]")], dtype=torch.long)
        self.eos = torch.tensor([tokenizer_src.token_to_id("[EOS]")], dtype=torch.long)
        self.pad = torch.tensor([tokenizer_src.token_to_id("[PAD]")], dtype=torch.long)
    
    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self, idx):
        item = self.ds[idx]
        src_text = item['translation'][config['lang_src']]
        tgt_text = item['translation'][config['lang_tgt']]
        
        src_tokens = self.tokenizer_src.encode(src_text).ids[:self.seq_len-2]
        tgt_tokens = self.tokenizer_tgt.encode(tgt_text).ids[:self.seq_len-2]
        
        encoder_input = [self.sos.item()] + src_tokens + [self.eos.item()]
        decoder_input = [self.sos.item()] + tgt_tokens
        label = tgt_tokens + [self.eos.item()]
        
        # Padding
        encoder_input = encoder_input + [self.pad.item()] * (self.seq_len - len(encoder_input))
        decoder_input = decoder_input + [self.pad.item()] * (self.seq_len - len(decoder_input))
        label = label + [self.pad.item()] * (self.seq_len - len(label))
        
        return {
            "encoder_input": torch.tensor(encoder_input, dtype=torch.long),
            "decoder_input": torch.tensor(decoder_input, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
            "src_text": src_text,
            "tgt_text": tgt_text
        }

dataset = SimpleDataset(ds_raw, tokenizer_src, tokenizer_tgt, config['seq_len'])
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_dataloader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False)

print(f"✓ Entrenamiento: {len(train_dataset)} muestras")
print(f"✓ Validación: {len(val_dataset)} muestras")

print("\n[4/6] Creando modelo...")

class SimpleTransformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=128):
        super().__init__()
        self.d_model = d_model
        self.encoder_embedding = nn.Embedding(src_vocab, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=256, 
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=256, 
            dropout=0.1, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        
        self.fc_out = nn.Linear(d_model, tgt_vocab)
    
    def forward(self, src, tgt):
        src_emb = self.encoder_embedding(src)
        tgt_emb = self.decoder_embedding(tgt)
        
        # Encoder
        src_mask = (src != tokenizer_src.token_to_id('[PAD]'))
        memory = self.encoder(src_emb, src_key_padding_mask=~src_mask)
        
        # Decoder
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1))
        tgt_padding_mask = (tgt != tokenizer_tgt.token_to_id('[PAD]'))
        output = self.decoder(
            tgt_emb, memory, 
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=~tgt_padding_mask,
            memory_key_padding_mask=~src_mask
        )
        
        return self.fc_out(output)

model = SimpleTransformer(
    tokenizer_src.get_vocab_size(),
    tokenizer_tgt.get_vocab_size(),
    d_model=config['d_model']
)

print(f"✓ Modelo creado: {sum(p.numel() for p in model.parameters()):,} parámetros")

device = torch.device('cpu')
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'))

losses = []
accuracies = []

for epoch in range(config['num_epochs']):
    model.train()
    total_loss = 0
    
    for batch in tqdm(train_dataloader, desc=f'Época {epoch+1}/{config["num_epochs"]}'):
        optimizer.zero_grad()
        
        src = batch['encoder_input'].to(device)
        tgt = batch['decoder_input'].to(device)
        label = batch['label'].to(device)
        
        output = model(src, tgt[:, :-1])
        loss = criterion(
            output.reshape(-1, tokenizer_tgt.get_vocab_size()),
            label[:, 1:].reshape(-1)
        )
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_dataloader)
    losses.append(avg_loss)
    
    # Validación
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in val_dataloader:
            src = batch['encoder_input'].to(device)
            tgt = batch['decoder_input'].to(device)
            label = batch['label'].to(device)
            
            output = model(src, tgt[:, :-1])
            predictions = output.argmax(dim=-1)
            
            mask = label[:, 1:] != tokenizer_tgt.token_to_id('[PAD]')
            if mask.sum() > 0:
                correct += (predictions[mask] == label[:, 1:][mask]).sum().item()
                total += mask.sum().item()
    
    accuracy = (correct / total * 100) if total > 0 else 0
    accuracies.append(accuracy)
    
    print(f'Época {epoch+1}: Pérdida = {avg_loss:.3f}, Precisión = {accuracy:.1f}%')

# Gráfica 1: Pérdida vs Época
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, len(losses) + 1), losses, 'b-o', linewidth=2, markersize=8)
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.title('Pérdida durante el Entrenamiento')
plt.grid(True, alpha=0.3)
plt.xticks(range(1, len(losses) + 1))

# Añadir valores en la gráfica
for i, loss in enumerate(losses):
    plt.annotate(f'{loss:.2f}', 
                xy=(i+1, loss),
                xytext=(0, 10),
                textcoords='offset points',
                ha='center',
                fontsize=9,
                color='blue')

# Gráfica 2: Precisión vs Época
plt.subplot(1, 2, 2)
plt.plot(range(1, len(accuracies) + 1), accuracies, 'g-s', linewidth=2, markersize=8)
plt.xlabel('Época')
plt.ylabel('Precisión (%)')
plt.title('Precisión en Validación')
plt.grid(True, alpha=0.3)
plt.xticks(range(1, len(accuracies) + 1))

# Añadir valores en la gráfica
for i, acc in enumerate(accuracies):
    plt.annotate(f'{acc:.1f}%', 
                xy=(i+1, acc),
                xytext=(0, 10),
                textcoords='offset points',
                ha='center',
                fontsize=9,
                color='green')

plt.tight_layout()
plt.savefig('grafica_entrenamiento.png', dpi=150, bbox_inches='tight')
print("✓ Gráfica 1 guardada: 'grafica_entrenamiento.png'")

# Gráfica 3: Comparación Pérdida vs Precisión
plt.figure(figsize=(8, 6))

# Eje X compartido (épocas)
epochs = range(1, len(losses) + 1)

# Crear dos ejes Y
fig, ax1 = plt.subplots(figsize=(10, 6))

color1 = 'tab:blue'
ax1.set_xlabel('Época')
ax1.set_ylabel('Pérdida', color=color1)
ax1.plot(epochs, losses, color=color1, marker='o', linewidth=2, label='Pérdida')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True, alpha=0.3)

# Segundo eje Y (precisión)
ax2 = ax1.twinx()
color2 = 'tab:green'
ax2.set_ylabel('Precisión (%)', color=color2)
ax2.plot(epochs, accuracies, color=color2, marker='s', linewidth=2, label='Precisión')
ax2.tick_params(axis='y', labelcolor=color2)

# Título y leyenda
plt.title('Comparación: Pérdida vs Precisión')
fig.tight_layout()
plt.savefig('grafica_comparacion.png', dpi=150, bbox_inches='tight')
print("✓ Gráfica 2 guardada: 'grafica_comparacion.png'")

# Gráfica 4: Mejora porcentual
plt.figure(figsize=(8, 5))

if len(losses) > 1:
    improvements = []
    for i in range(1, len(losses)):
        improvement = ((losses[i-1] - losses[i]) / losses[i-1]) * 100
        improvements.append(improvement)
    
    plt.bar(range(1, len(improvements) + 1), improvements, color='orange', alpha=0.7)
    plt.xlabel('Intervalo de Épocas')
    plt.ylabel('Mejora en Pérdida (%)')
    plt.title('Mejora Porcentual entre Épocas')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Añadir valores en barras
    for i, imp in enumerate(improvements):
        plt.text(i+1, imp + 0.5, f'{imp:.1f}%', ha='center', fontsize=10)
    
    plt.xticks(range(1, len(improvements) + 1), 
               [f'Época {i}-{i+1}' for i in range(1, len(improvements) + 1)])
    
    plt.savefig('grafica_mejora.png', dpi=150, bbox_inches='tight')
    print("✓ Gráfica 3 guardada: 'grafica_mejora.png'")

# ========== REPORTE FINAL ==========
print("\n" + "="*60)
print("REPORTE FINAL DEL ENTRENAMIENTO")
print("="*60)

print(f"\nRESULTADOS POR ÉPOCA:")
print("-" * 40)
for i, (loss, acc) in enumerate(zip(losses, accuracies), 1):
    print(f"Época {i}:  Pérdida = {loss:7.3f}  |  Precisión = {acc:5.1f}%")

print(f"\nESTADÍSTICAS FINALES:")
print("-" * 40)
print(f"Épocas completadas: {config['num_epochs']}")
print(f"Pérdida inicial:    {losses[0]:.3f}")
print(f"Pérdida final:      {losses[-1]:.3f}")

if len(losses) > 1:
    total_improvement = ((losses[0] - losses[-1]) / losses[0]) * 100
    print(f"Mejora total:       {total_improvement:.1f}%")

print(f"Precisión final:    {accuracies[-1]:.1f}%")
print(f"Tamaño del modelo:  {sum(p.numel() for p in model.parameters()):,} parámetros")

# ========== GUARDAR MODELO Y RESULTADOS ==========
print(f"\nARCHIVOS GENERADOS:")
print("-" * 40)

# Guardar modelo
Path(config['model_folder']).mkdir(parents=True, exist_ok=True)
model_path = Path(config['model_folder']) / f"{config['model_basename']}final.pt"
torch.save({
    'epoch': config['num_epochs'],
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'losses': losses,
    'accuracies': accuracies,
    'config': config
}, model_path)
print(f"✓ Modelo: {model_path}")

# Guardar resultados en texto
with open('resultados_entrenamiento.txt', 'w', encoding='utf-8') as f:
    f.write("RESULTADOS DEL ENTRENAMIENTO\n")
    f.write("="*50 + "\n\n")
    f.write(f"Dataset: {len(ds_raw)} muestras\n")
    f.write(f"Épocas: {config['num_epochs']}\n")
    f.write(f"Batch size: {config['batch_size']}\n")
    f.write(f"Longitud secuencia: {config['seq_len']}\n\n")
    
    f.write("RESULTADOS POR ÉPOCA:\n")
    f.write("-"*40 + "\n")
    for i, (loss, acc) in enumerate(zip(losses, accuracies), 1):
        f.write(f"Época {i}: Pérdida = {loss:.3f}, Precisión = {acc:.1f}%\n")
    
    f.write(f"\nMejora total: {total_improvement if len(losses) > 1 else 0:.1f}%\n")
    f.write(f"Precisión final: {accuracies[-1]:.1f}%\n")
    f.write(f"Parámetros del modelo: {sum(p.numel() for p in model.parameters()):,}\n")

print(f"✓ Resultados: resultados_entrenamiento.txt")
print(f"✓ Gráfica 1: grafica_entrenamiento.png")
print(f"✓ Gráfica 2: grafica_comparacion.png")
if len(losses) > 1:
    print(f"✓ Gráfica 3: grafica_mejora.png")

print("\n" + "="*60)
print("¡ENTRENAMIENTO Y GRÁFICAS COMPLETADAS!")
print("="*60)