# EchoForge AI (Abandoned)

Legacy Java chatbot training/testing project built with Maven.

## Owner

- Name: **TamKungZ_**
- Email: **kittiwut.pimpromma@gmail.com**

## Timeline

- Create testing date: **1 August 2025**
- Come back to maintain date: **28 February 2026**

## Project Structure

- `src/main/java/me/tamkungz/lightchatbot` — chatbot core, training, dataset iterator, utility tester.
- `src/main/resources/dataset` — conversation/training datasets.
- `src/main/resources/models` — model checkpoints used by the project.

## Requirements

- Java 17
- Maven 3.8+

## Build

```bash
mvn clean package
```

Build artifacts are generated in `target/`.

## Run

```bash
java -jar target/echoforge-ai-1.0.0-shaded.jar
```

## Notes for Future You

- Main project config is in `pom.xml`.
- Java package base has been refactored to `me.tamkungz.echoforge`.
- Keep generated artifacts out of Git using `.gitignore`.


