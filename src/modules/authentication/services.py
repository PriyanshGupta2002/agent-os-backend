from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.security import hash_password
from modules.authentication.models import User
from core.security import verify_password, create_access_token


class UserAlreadyExistsError(Exception):
    pass


class InvalidCredentialsError(Exception):
    pass


class InactiveUserError(Exception):
    pass


async def register_user(
    db: AsyncSession,
    email: str,
    password: str,
) -> User:
    normalized_email = email.strip().lower()

    # Check whether the email already exists
    result = await db.execute(select(User).where(User.email == normalized_email))
    existing_user = result.scalar_one_or_none()

    if existing_user:
        raise UserAlreadyExistsError("Email already registered")

    # Hash the password before storing it
    user = User(
        email=normalized_email,
        hashed_password=hash_password(password),
    )

    db.add(user)

    try:
        await db.commit()
        await db.refresh(user)
    except IntegrityError:
        await db.rollback()
        raise UserAlreadyExistsError("Email already registered")

    return user


async def login_user(
    db: AsyncSession,
    email: str,
    password: str,
) -> tuple[User, str]:
    normalized_email = email.strip().lower()

    result = await db.execute(select(User).where(User.email == normalized_email))
    user = result.scalar_one_or_none()

    # Use the same error for unknown email and wrong password
    if not user or not verify_password(password, user.hashed_password):
        raise InvalidCredentialsError("Invalid email or password")

    if not user.is_active:
        raise InactiveUserError("Account is inactive")

    access_token = create_access_token(subject=str(user.id))

    return user, access_token
