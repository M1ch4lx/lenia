# Lenia – symulator i eksperymenty (Python)

Projekt z przedmiotu **Informatyka Systemów Złożonych**, temat 15: „Ciągłe i uczone automaty komórkowe: Lenia i neuronowe automaty komórkowe”.

Ten etap obejmuje odtworzenie *Orbium bicaudatus* i serie eksperymentów z regeneracją, ruchem oraz stabilnością wzorów Lenii.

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

## Serie eksperymentów

```bash
python lenia_experiments.py --list
python lenia_experiments.py all
python lenia_experiments.py geometria-uszkodzenia zderzenia --seed 2026
```

Każda seria zapisuje wyniki w swoim podkatalogu w `wyniki_eksperymentow/`. Opcja `--out` zmienia katalog nadrzędny. W `podsumowanie.csv` znajduje się jeden wiersz na próbę, w `pomiary.csv` zapisane są szeregi czasowe, a `ksztalty.png` pokazuje klatki z wybranych prób. Dodatkowe wykresy i pliki CSV zawierają pomiary specyficzne dla danej serii. Symulacje seryjne zapisują wykresy bez otwierania okien.

Plik `animacja.gif` odtwarza wybrane przebiegi z każdej serii. W próbach regeneracji można śledzić uszkodzony wzór obok kontroli, a turkusowe komórki na klatce przed cięciem wskazują miejsce ubytku. Zegar pokazuje czas symulacji. Powiększony kadr podąża za wzorem, a miniatura pokazuje jego położenie na pełnej planszy. Seria `katalog` zapisuje także osobny GIF dla każdego z trzech wzorów. Flaga `--no-gif` pomija generowanie animacji.

| Seria | Co porównuje |
| --- | --- |
| `prog-uszkodzen` | Jedenaście promieni cięcia przy tym samym położeniu i w tym samym momencie. Obejmuje promień 7 z pierwotnej próby. |
| `miejsce-uszkodzenia` | Środek, przód, tył i oba boki przy utracie 2%, 5%, 7,5% lub 10% masy. Przód wyznacza kierunek ruchu przed cięciem. |
| `geometria-uszkodzenia` | Dysk, pas poprzeczny i losowe ubytki przy utracie od 2,5% do 12,5% masy. Na każdym poziomie jest osiem losowań i po jednej deterministycznej próbie dysku i pasa. |
| `powtarzane-uszkodzenia` | Jedno lub sześć cięć przy utracie 2% albo 3,5% bieżącej masy na cięcie. Odstępy wynoszą od 0,5 do 8 jednostek czasu. |
| `mapa-parametrow` | 99 par `mu, sigma` przy tym samym stanie startowym. Mapa pokazuje klasę zachowania, masę i prędkość środka masy. |
| `impuls-parametrow` | Dodatnie i ujemne zmiany `mu` na trzy różne czasy. Ocena zaczyna się po przywróceniu początkowej reguły. |
| `zderzenia` | Dwa Orbium poruszające się ku sobie z różnymi przesunięciami torów. Kontrola sumuje stany obu wzorów ewoluujących osobno. Mierzone są m.in. odchylenie L1 od kontroli i liczba spójnych składników. |
| `ziarna` | Orbium, dysk Gaussa, dwa pierścienie, układy płatów, krzyż i łuk. Wszystkie stany startują z masą Orbium przy tej samej regule. |
| `katalog` | *Orbium bicaudatus*, *Gyrorbium gyrans* i *Pentafolium lithos* po usunięciu takiego samego odsetka masy. Każdy wzór ma własną regułę i kontrolę. |
| `krok-czasu` | Osiem wartości `dt` przy tym samym stanie startowym i czasie końcowym 40. Kształt jest porównywany z przebiegiem dla `dt = 0.1`. |

### Jak czytać wyniki

- W próbach cięcia pierwsze uszkodzenie następuje w kroku 180. Po ostatnim cięciu każda próba trwa jeszcze 24 jednostki czasu. Przy zadanej utracie masy zerowane są komórki w kolejności wyznaczonej przez maskę. Stan ostatniej komórki może zostać zmniejszony częściowo, żeby trafić w zadany odsetek. `uszkodzenia.csv` zapisuje masę przed i po każdym zaplanowanym cięciu.
- Regenerację rejestrujemy, gdy przez co najmniej 3 jednostki czasu w próbkowanych pomiarach masa jest w granicach ±10% kontroli, a podobieństwo kształtu wynosi co najmniej 0,80. Porównanie używa rozmytego indeksu Jaccarda na stanach komórek po wycentrowaniu na torusie i dopasowaniu obrotu na podstawie osi głównej oraz obrotów o wielokrotności 90°. Kontrola pochodzi z tego samego kroku. Czas do regeneracji liczymy do chwili potwierdzenia, a zgodność w ostatnim pomiarze i prędkość podajemy osobno.
- Mapa parametrów i seria ziaren stosują te same progi do klasyfikacji po 40 jednostkach czasu. Zanik oznacza masę poniżej `1e-8`, a ekspansja co najmniej 12% siatki ze stanem `A ≥ 0.1`. Trwały wzór mieści się w zakresie zmian masy do 20% masy końcowej i ma podobieństwo końca do początku ostatnich 8 jednostek czasu co najmniej 0,75. Próg ruchu to średnia prędkość 0,5 komórki na jednostkę czasu. Pozostałe przebiegi trafiają do klasy niestabilnej.
- W zderzeniach składniki obejmują co najmniej 8 komórek z `A ≥ 0.1`, połączonych bokami z uwzględnieniem okresowych brzegów. Prędkość w `pomiary.csv` dotyczy wspólnego środka masy pary. Przy zaniku wzoru lub przy skoku środka masy wywołanym cięciem prędkość jest zapisywana jako `nan`.

### Obserwacje z domyślnych prób

- W położeniu cięcia z pierwotnej próby Orbium odtworzyło się po usunięciu około 4,7% masy (promień 2,25), a po usunięciu około 7,4% (promień 2,5) zanikło.
- Przy utracie 5% masy Orbium zanikło po cięciu centralnym i poprzecznym, a zregenerowało się we wszystkich 8 próbach z losowym rozmieszczeniem ubytków przy ziarnie 2026.
- *Pentafolium lithos* spełniło kryterium regeneracji po usunięciu 20% masy ze środka w ciągu 12 jednostek czasu. W tej próbie oba pozostałe wzory zanikły.
- W serii ziaren z małego pierścienia powstał trwały stacjonarny wzór. Większy pierścień o tej samej masie zanikł.

## Bookmatch i Third Light

Lokalne konfiguracje [Bookmatch](configurations/bookmatch.json) i [Third Light](configurations/third-light.json) można odtworzyć z plików JSON. Porównanie wykorzystuje planszę 256 × 256 i wspólny czas symulacji od 0 do 80. Plik Third Light zawiera także kontrolę z identyczną regułą i tymi samymi dwoma wzorami startowymi rozsuniętymi na 64 zamiast 56 komórek.

- [Animacja porównawcza](nowe_wzorce/porownanie.gif) pokazuje Bookmatch w pełnym kadrze i w zbliżeniu oraz oba warianty Third Light.
- [Atlas kształtów](nowe_wzorce/atlas.png) zestawia te same chwile dla wszystkich trzech konfiguracji.
- [Wykres dynamiki](nowe_wzorce/dynamika.png) pokazuje masę względną i liczbę aktywnych komórek w każdej kolumnie siatki w czasie.

Bookmatch rozrasta się w labiryntową teksturę, osiągając w chwili `t = 80` około 132 razy większą masę niż na początku. W Third Light przy rozstawie 56 komórek oba wzory łączą się i powstaje jeden pulsujący pierścień. Przy 64 komórkach na końcu nadal widać dwa osobne pierścienie.

```bash
python lenia_nowe_wzorce.py
python lenia_json.py configurations/third-light.json --index 1 --out wyniki_third_light_kontrola
```

## Jak działa model

Stan `A` to tablica `N×N` z liczbami od 0 do 1. Znormalizowane jądro `K` jest gładkim pierścieniem. Potencjał obliczamy przez cykliczną konwolucję FFT:

`U = ifft(fft(A) * fft(K))`.

Wzrost komórki obliczamy z funkcji:

`G(U) = 2 exp[-0.5 ((U-mu)/sigma)^2] - 1`.

Na koniec wykonujemy aktualizację:

`A_next = clip(A + dt * G(U), 0, 1)`.

Stan początkowy Orbium (20×20) pochodzi z oficjalnego notebooka autora Lenii. Parametry prototypu to `R = 13`, `mu = 0.15`, `sigma = 0.014`, `dt = 0.1`, a więc `T = 10`. W publikacji Chan analizuje również Orbium przy innych rozdzielczościach przestrzennych i parametrach (np. `sigma = 0.016` dla `R = 185` w ryc. 5). Pentafolium używa dwóch gładkich pierścieni w tym samym jądrze.

Jest to **numeryczne przybliżenie** automatu ciągłego: symulacja wykorzystuje skończoną siatkę i małe dyskretne kroki czasu. Dla wydajności brzegi są okresowe, czyli siatka ma topologię torusa.

## Pierwsza obserwacja (uruchomienie kontrolne)

Przetestowano 350 kroków na siatce 128×128. Początkowa masa wynosiła około **75.10**, a po fazie przejściowej stabilizowała się w okolicach **68.7**. Orbium przemieszczało się po siatce, utrzymując zbliżony kształt. Masa oznacza tutaj sumę stanów wszystkich komórek, a nie masę fizyczną w gramach.

Przy teście uszkodzenia (krok 180, promień 7) masa spadła z około **68.9** do **29.3** w chwili uszkodzenia, a następnie spadła do zera. To punkt odniesienia dla serii `prog-uszkodzen`.

Prędkość to różnica położenia środka masy między kolejnymi krokami podzielona przez `dt`. Kod uwzględnia przechodzenie przez okresowe brzegi, aby uniknąć sztucznych skoków przy przecięciu krawędzi. Pomiar nie jest jeszcze zaawansowanym śledzeniem tożsamości kilku organizmów.

## Co dalej (według wymagań projektu)

1. Zaimplementować NCA w PyTorch z 16 kanałami, filtrami Sobela, małą siecią aktualizującą i losową maską aktualizacji.
2. Nauczyć NCA odtwarzać mały obraz, potem wprowadzić pulę stanów i uszkodzenia.
3. Porównać stabilność, regenerację, emergencję i koszt obliczeniowy obu modeli.

## Źródła

- Bert W.-C. Chan, *Lenia: Biology of Artificial Life*, Complex Systems 28(3), 251–286 (2019), DOI: https://doi.org/10.25088/ComplexSystems.28.3.251
- Bert W.-C. Chan, [*Lenia and Expanded Universe*](https://arxiv.org/abs/2005.03742), ALIFE 2020, s. 221–229.
- Bert W.-C. Chan, [oficjalny notebook demonstracyjny](https://github.com/Chakazul/Lenia/blob/master/Jupyter/Lenia.ipynb) i [katalog wzorów](https://github.com/Chakazul/Lenia/blob/master/Python/animals.json). W repozytorium są użyte wpisy `OG2g` i `2F5l` z [licencją MIT](dane/LICENSE-Chan.txt).
- Alexander Mordvintsev et al., *Growing Neural Cellular Automata*, Distill (2020), DOI: https://doi.org/10.23915/distill.00023

Implementacja symulatora, pomiarów i wykresów w `lenia_orbium.py` jest odrębna od kodu notebooka źródłowego; reprodukuje model i wykorzystuje opisany tam wzorzec Orbium jako dane startowe.
