from cryptography.fernet import Fernet, InvalidToken

from core.config import settings


def get_fernet() -> Fernet:
    if not settings.integration_encryption_key:
        raise RuntimeError("Integration encryption key is not configured")

    return Fernet(settings.integration_encryption_key.encode())


def encrypt_credentials(credentials: str) -> str:
    fernet = get_fernet()
    encrypted = fernet.encrypt(credentials.encode())
    return encrypted.decode()


def decrypt_credentials(encrypted_credentials: str) -> str:
    fernet = get_fernet()

    try:
        decrypted = fernet.decrypt(encrypted_credentials.encode())
        return decrypted.decode()
    except InvalidToken as exc:
        raise ValueError("Unable to decrypt integration credentials") from exc
