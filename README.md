# Lenia – pierwszy prototyp z Orbium (Python)

Projekt z przedmiotu **Informatyka Systemów Złożonych**, temat 15: „Ciągłe i uczone automaty komórkowe: Lenia i neuronowe automaty komórkowe”.

Ten etap obejmuje **Lenię**, a nie jeszcze trening neuronowego automatu komórkowego (NCA). Celem jest odtworzenie znanego organizmu *Orbium bicaudatus*, obejrzenie jego ruchu i pomiar podstawowych wielkości.

## Instalacja

Wymagany Python 3.10+.

```bash
python -m pip install -r requirements.txt
```

## Uruchamianie

Zapis PNG i CSV oraz pokazanie okna z animacją:

```bash
python lenia_orbium.py
```

Zapis animacji GIF bez otwierania okna (np. w Colabie lub na serwerze):

```bash
python lenia_orbium.py --save-gif --no-show
```

Test zmiany parametrów (zwróć uwagę na masę i zachowanie):

```bash
python lenia_orbium.py --mu 0.14 --sigma 0.016 --no-show --out test_parametrow
```

Test odporności na uszkodzenie:

```bash
python lenia_orbium.py --steps 350 --damage-at 180 --damage-radius 7 --no-show --out test_uszkodzenia
```

Pomoc ze wszystkimi parametrami:

```bash
python lenia_orbium.py --help
```

## Pliki wynikowe

Program tworzy katalog `wyniki_orbium/` zawierający:

- `podglad_i_masa.png` – cztery wycentrowane obrazy organizmu, przebieg masy i przemieszczenie środka masy;
- `pomiary.csv` – pomiary po każdym kroku: krok, czas, masa, x/y środka masy i prędkość;
- `orbium.gif` – animacja (tylko po użyciu `--save-gif`). Lewy panel pokazuje pełną siatkę, a prawy powiększenie śledzące organizm.

## Jak działa model

Stan `A` to tablica `N×N` z liczbami od 0 do 1. Znormalizowane jądro `K` jest gładkim pierścieniem. Potencjał obliczamy przez cykliczną konwolucję FFT:

`U = ifft(fft(A) * fft(K))`.

Wzrost komórki obliczamy z funkcji:

`G(U) = 2 exp[-0.5 ((U-mu)/sigma)^2] - 1`.

Na koniec wykonujemy aktualizację:

`A_next = clip(A + dt * G(U), 0, 1)`.

Stan początkowy Orbium (20×20) pochodzi z oficjalnego notebooka autora Lenii. Parametry prototypu to `R = 13`, `mu = 0.15`, `sigma = 0.014`, `dt = 0.1`, a więc `T = 10`. W publikacji Chan analizuje również Orbium przy innych rozdzielczościach przestrzennych i parametrach (np. `sigma = 0.016` dla `R = 185` w ryc. 5).

Jest to **numeryczne przybliżenie** automatu ciągłego: symulacja wykorzystuje skończoną siatkę i małe dyskretne kroki czasu. Dla wydajności brzegi są okresowe, czyli siatka ma topologię torusa.

## Pierwsza obserwacja (uruchomienie kontrolne)

Przetestowano 350 kroków na siatce 128×128. Początkowa masa wynosiła około **75.10**, a po fazie przejściowej stabilizowała się w okolicach **68.7**. Orbium przemieszczało się po siatce, utrzymując zbliżony kształt. Masa oznacza tutaj sumę stanów wszystkich komórek, a nie masę fizyczną w gramach.

Przy teście uszkodzenia (krok 180, promień 7) masa spadła z około **68.9** do **29.3** w chwili uszkodzenia, a następnie spadła do zera. **To konkretne uszkodzenie nie zostało zregenerowane**. Nie należy z tego wnioskować, że wszystkie warianty Lenii są zawsze odporne ani że zawsze giną — potrzebne są doświadczenia z różnymi typami i rozmiarami uszkodzeń.

Prędkość to różnica położenia środka masy między kolejnymi krokami podzielona przez `dt`. Kod uwzględnia przechodzenie przez okresowe brzegi, aby uniknąć sztucznych skoków przy przecięciu krawędzi. Pomiar nie jest jeszcze zaawansowanym śledzeniem tożsamości kilku organizmów.

## Co dalej (według wymagań projektu)

1. Przeskanować siatkę parametrów `mu, sigma` i sklasyfikować przypadki na: zanik, niekontrolowany wzrost, trwały poruszający się wzorzec.
2. Wykonać testy małych zaburzeń i obliczyć miary stabilności po określonym czasie.
3. Zaimplementować NCA w PyTorch: 16 kanałów, filtry Sobela, małą sieć aktualizującą, losową maskę aktualizacji.
4. Nauczyć NCA odtwarzać mały obraz, potem wprowadzić pulę stanów i uszkodzenia.
5. Porównać stabilność, regenerację, emergencję i koszt obliczeniowy obu modeli.

## Źródła

- Bert W.-C. Chan, *Lenia: Biology of Artificial Life*, Complex Systems 28(3), 251–286 (2019), DOI: https://doi.org/10.25088/ComplexSystems.28.3.251
- Bert W.-C. Chan, oficjalny notebook demonstracyjny: https://github.com/Chakazul/Lenia/blob/master/Jupyter/Lenia.ipynb
- Alexander Mordvintsev et al., *Growing Neural Cellular Automata*, Distill (2020), DOI: https://doi.org/10.23915/distill.00023

Implementacja symulatora, pomiarów i wykresów w `lenia_orbium.py` jest odrębna od kodu notebooka źródłowego; reprodukuje model i wykorzystuje opisany tam wzorzec Orbium jako dane startowe.
