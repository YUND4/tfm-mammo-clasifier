"""
ENTRENAMIENTO FINAL COMPLETO
Ejecuta VinDr y CMMD secuencialmente
"""
import subprocess
import sys
from pathlib import Path
from datetime import datetime

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')

def run_script(script_name):
    """Ejecuta un script y muestra output en tiempo real"""
    script_path = BASE / 'scripts' / script_name
    print(f"\n{'='*60}")
    print(f"INICIANDO: {script_name}")
    print(f"Hora: {datetime.now().strftime('%H:%M:%S')}")
    print('='*60 + '\n')
    
    process = subprocess.Popen(
        [sys.executable, str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    
    for line in process.stdout:
        print(line, end='')
    
    process.wait()
    return process.returncode

def main():
    print("="*60)
    print("ENTRENAMIENTO FINAL - AMBOS MODELOS")
    print(f"Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Primero VinDr (más rápido, menos datos)
    ret1 = run_script('train_final_vindr.py')
    
    if ret1 != 0:
        print("\n[ERROR] Falló entrenamiento VinDr")
        return
    
    # Luego CMMD
    ret2 = run_script('train_final_cmmd.py')
    
    if ret2 != 0:
        print("\n[ERROR] Falló entrenamiento CMMD")
        return
    
    print("\n" + "="*60)
    print("ENTRENAMIENTO COMPLETO")
    print(f"Fin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Verificar modelos
    models_dir = BASE / 'modelos_finales'
    print(f"\nModelos en {models_dir}:")
    for pt_file in models_dir.glob('*.pt'):
        size_mb = pt_file.stat().st_size / (1024*1024)
        print(f"  {pt_file.name}: {size_mb:.1f} MB")

if __name__ == '__main__':
    main()
