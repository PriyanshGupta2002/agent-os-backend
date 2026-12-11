import pytest
from cryptography.fernet import Fernet

from core import encryption


@pytest.fixture
def encryption_key(monkeypatch):
    key = Fernet.generate_key().decode()

    monkeypatch.setattr(
        encryption.settings,
        "integration_encryption_key",
        key,
    )

    return key


def test_encrypt_and_decrypt_credentials(encryption_key):
    original = '{"access_token": "test-secret-token-123"}'

    encrypted = encryption.encrypt_credentials(original)
    decrypted = encryption.decrypt_credentials(encrypted)

    assert encrypted != original
    assert original not in encrypted
    assert decrypted == original


def test_encryption_produces_different_ciphertext(encryption_key):
    original = '{"access_token": "test-token"}'

    encrypted_1 = encryption.encrypt_credentials(original)
    encrypted_2 = encryption.encrypt_credentials(original)

    assert encrypted_1 != encrypted_2


def test_decrypt_with_wrong_key_fails(monkeypatch):
    original_key = Fernet.generate_key().decode()
    wrong_key = Fernet.generate_key().decode()

    monkeypatch.setattr(
        encryption.settings,
        "integration_encryption_key",
        original_key,
    )

    encrypted = encryption.encrypt_credentials("secret-token")

    monkeypatch.setattr(
        encryption.settings,
        "integration_encryption_key",
        wrong_key,
    )

    with pytest.raises(ValueError, match="Unable to decrypt"):
        encryption.decrypt_credentials(encrypted)


def test_decrypt_invalid_token_fails(encryption_key):
    with pytest.raises(ValueError, match="Unable to decrypt"):
        encryption.decrypt_credentials("invalid-encrypted-value")


def test_missing_encryption_key_fails(monkeypatch):
    monkeypatch.setattr(
        encryption.settings,
        "integration_encryption_key",
        "",
    )

    with pytest.raises(RuntimeError, match="not configured"):
        encryption.encrypt_credentials("secret-token")
