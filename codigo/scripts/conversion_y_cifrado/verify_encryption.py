import sys
sys.stdout.reconfigure(encoding="utf-8")

import hashlib
import argparse
from Crypto.Cipher import AES
from Crypto.Util.Padding import unpad


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verifica la correccion del cifrado AES-128-CBC"
    )
    parser.add_argument("original", help="Ruta del fichero .tflite original")
    parser.add_argument("encrypted", help="Ruta del fichero .enc cifrado")
    parser.add_argument("key_hex", help="Clave AES completa en hexadecimal (32 caracteres)")
    return parser.parse_args()


def main():
    args = parse_args()

    #Leer fichero original y calcular su hash
    with open(args.original, "rb") as f:
        original_bytes = f.read()
    hash_original = hashlib.sha256(original_bytes).hexdigest()

    #Leer fichero cifrado
    with open(args.encrypted, "rb") as f:
        encrypted_data = f.read()

    iv = encrypted_data[:16]
    ciphertext = encrypted_data[16:]

    #Descifrar
    key = bytes.fromhex(args.key_hex)
    cipher = AES.new(key, AES.MODE_CBC, iv)
    decrypted_bytes = unpad(cipher.decrypt(ciphertext), AES.block_size)

    hash_descifrado = hashlib.sha256(decrypted_bytes).hexdigest()

    #Comparar
    coinciden = hash_original == hash_descifrado

    print(f"  VERIFICACION DEL CIFRADO AES-128-CBC")
    print(f"-------------------------------------------------------------")

    print(f"\n  Fichero original:    {args.original}")
    print(f"  Tamano original:     {len(original_bytes):,} bytes")
    print(f"\n  Fichero cifrado:     {args.encrypted}")
    print(f"  Tamano cifrado:      {len(encrypted_data):,} bytes")
    print(f"  Tamano descifrado:   {len(decrypted_bytes):,} bytes")

    print(f"\n{'-'*72}")
    print(f"  Hash SHA-256 original:    {hash_original}")
    print(f"  Hash SHA-256 descifrado:  {hash_descifrado}")
    print(f"{'-'*72}")

    if coinciden:
        print(f"\n  RESULTADO: LOS HASHES COINCIDEN")
        print(f" El ciclo cifrado-descifrado es reversible.")
    else:
        print(f"\n  ERROR: LOS HASHES NO COINCIDEN")
        print(f"  El descifrado ha producido datos diferentes al original.")

    print(f"-------------------------------------------------------------")



if __name__ == "__main__":
    main()
