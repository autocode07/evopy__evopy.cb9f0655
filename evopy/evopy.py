"""Module used for the execution of the evolutionary algorithm."""
import numpy as np

from evopy.individual import Individual
from evopy.progress_report import ProgressReport


class EvoPy:
    """Main class of the EvoPy package."""

    def run(self):
        """Run the evolutionary strategy algorithm.

        :return the best genotype found
        """
        if self.individual_length == 0:
            return None

        population = self._init_population()
        best = sorted(population, reverse=self.maximize,
                      key=lambda individual: individual.evaluate(self.fitness_function))[0]

        for generation in range(self.generations):
            children = [parent.reproduce() for _ in range(self.num_children)
                        for parent in population]
            population = sorted(children + population, reverse=self.maximize,
                                key=lambda individual: individual.evaluate(self.fitness_function))
            population = population[:self.population_size]
            if not self.maximize:
                best = population[0] if population[0].fitness > best.fitness else best
            else:
                best = population[0] if population[0].fitness < best.fitness else best

            if self.reporter is not None:
                self.reporter(ProgressReport(generation, best.genotype, best.fitness))

        return best.genotype

    def _init_population(self):
        return [
            Individual(
                self.warm_start + np.random.normal(
                    loc=self.mean, scale=self.std, size=self.individual_length
                ),
                np.random.randn()
            ) for _ in range(self.population_size)
        ]
