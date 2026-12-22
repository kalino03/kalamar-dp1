function [ber, numBits] = ofdm_core(EbNo, maxNumErrs, maxNumBits, M, varargin)
% OFDM_CORE  OFDM linka vo viaccestnom Rayleighovom kanali (spolocne jadro
% pre funkcie ofdm_qpsk, ofdm_16qam a ofdm_64qam, ktore sa zadavaju v bertool).
%
% Rovnaky model ako ofdm_ber.py (PyTorch, Devana):
%   N = 1024 subnosnych, CP = 16 vzoriek, L = 8 odbociek s exponencialnym
%   vykonovym profilom, blokovy unik (nova realizacia kanala pre kazdy OFDM
%   symbol), AWGN, ZF ekvalizacia s dokonalou znalostou kanala, Gray QAM.
%
% M je rad modulacie (4, 16 alebo 64).
% bertool zadava Eb/N0, simulacia pracuje s Es/N0 = Eb/N0 + 10*log10(log2(M)).

k = log2(M);

N = 1024; CP = 16; L = 8;
B = 50;                                   % pocet OFDM symbolov v jednej davke
pdp = exp(-(0:L-1).' / 2);
pdp = pdp / sum(pdp);                     % normovany vykon kanala = 1

EsN0 = 10^((EbNo + 10*log10(k)) / 10);    % prepocet Eb/N0 -> Es/N0 (linearne)
N0 = 1 / EsN0;                            % energia symbolu = 1

totErr = 0;
numBits = 0;
while (totErr < maxNumErrs) && (numBits < maxNumBits)
    if ~isempty(varargin) && isBERToolSimulationStopped(varargin{:})
        break
    end

    % vysielac: bity -> Gray QAM -> IFFT -> cyklicky prefix
    bits = randi([0 1], N*k, B);
    X = qammod(bits, M, 'gray', 'InputType', 'bit', 'UnitAveragePower', true);
    x = ifft(X) * sqrt(N);                % unitarna IFFT
    xcp = [x(end-CP+1:end, :); x];

    % kanal: L odbociek s Rayleighovym unikom + AWGN
    h = sqrt(pdp/2) .* (randn(L, B) + 1j*randn(L, B));
    y = zeros(size(xcp));
    for l = 1:L
        y(l:end, :) = y(l:end, :) + h(l, :) .* xcp(1:end-l+1, :);
    end
    y = y + sqrt(N0/2) * (randn(size(y)) + 1j*randn(size(y)));

    % prijimac: odobratie CP -> FFT -> ZF ekvalizacia -> demodulacia
    Y = fft(y(CP+1:CP+N, :)) / sqrt(N);
    H = fft(h, N);                        % odozva kanala na subnosnych
    bitsRx = qamdemod(Y ./ H, M, 'gray', 'OutputType', 'bit', 'UnitAveragePower', true);

    totErr = totErr + sum(bitsRx(:) ~= bits(:));
    numBits = numBits + numel(bits);
end

ber = totErr / numBits;
end
