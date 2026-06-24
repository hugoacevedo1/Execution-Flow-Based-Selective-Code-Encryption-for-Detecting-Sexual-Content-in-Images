
import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
import argparse
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cifra un fichero .tflite con AES-128-CBC"
    )
    parser.add_argument("input_path", help="Ruta del fichero a cifrar")
    parser.add_argument("output_path", help="Ruta del fichero cifrado de salida")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.input_path):
        print(f"ERROR: No se encuentra el fichero: {args.input_path}")
        sys.exit(1)

    # Leer fichero original
    with open(args.input_path, "rb") as f:
        plaintext = f.read()

    original_size = len(plaintext)

    #Generar clave AES-128 (16 bytes) e IV (16 bytes) 
    key = get_random_bytes(16)
    iv = get_random_bytes(16)

    #Cifrar con AES-128-CBC + PKCS5 padding
    cipher = AES.new(key, AES.MODE_CBC, iv)
    ciphertext = cipher.encrypt(pad(plaintext, AES.block_size))

    # Guardar: IV (16 bytes) + datos cifrados
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "wb") as f:
        f.write(iv)
        f.write(ciphertext)

    encrypted_size = 16 + len(ciphertext)  # IV + ciphertext

    #Dividir clave en dos mitades
    part_a = key[:8]
    part_b = key[8:]

    # Imprimir resultados
    
    print(f"  CIFRADO AES-128-CBC COMPLETADO")
    print(f"-------------------------------------------------------------")

    print(f"\n  Fichero original:  {args.input_path}")
    print(f"  Fichero cifrado:   {args.output_path}")

    print(f"\nTamano original:{original_size:>10,} bytes({original_size/1024:.1f} KB)")
    print(f"Tamano cifrado:{encrypted_size:>10,} bytes({encrypted_size/1024:.1f} KB)")
    print(f"Overhead:{encrypted_size - original_size:>10,} bytes(IV + padding)")

   
    print(f"  CLAVE AES-128 (dividida en dos mitades)")
    print(f"-------------------------------------------------------------")
    print(f"\nCLAVE_PARTE_A (local.properties): {part_a.hex().upper()}")
    print(f"CLAVE_PARTE_B (codigo Kotlin):{part_b.hex().upper()}")



if __name__ == "__main__":
    main()
